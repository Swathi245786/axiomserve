"""Command-line entry point:  `uv run axiom <command>`

Commands (Phase 1):
  check-env      print versions and whether Docker works
  prepare-data   download the 4 datasets, split them, save JSONL + manifest
  verify-gold    feed every gold solution to the verifiers (should be ~100% correct)
                 and every WRONG solution (should be ~0% correct)
  sandbox-check  run hostile test programs to prove the sandbox contains them

Commands (Phase 2):
  collect            run the LLM over problems and save traces (Colab GPU; or --backend fake)
  label              verify every collected answer + probe, write phase2_report.json (laptop)
  compare-manifests  prove two machines produced byte-identical datasets

Commands (Phase 3):
  train-controller   build features, train the controller (MLP + linear baseline),
                     replay all policies on held-out problems, write phase3_report.json

Commands (Phase 4):
  reencode           GPU: one teacher-forced pass over all answers -> hidden states and exact
                     full-vocabulary entropy (Triton kernel); also benchmarks the kernel
  kernel-bench       GPU: benchmark the Triton entropy kernel against PyTorch
  train-controller-v2  laptop: hidden-state probes, controller v2, probe-free controller,
                     sequence (GRU) controller, all compared against Phase 3

Commands (Phase 5):
  train-policy       cross-fitted predictions, value-of-compute policy (price-per-token dial),
                     per-request routing, budget-matched evaluation of every policy family
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__
from .controller.features import CODE_DATASETS
from .data import loaders, splits, store
from .data.known_issues import LEETCODE_BROKEN, MBPP_BROKEN
from .data.loaders import leetcode_family
from .types import Problem
from .verify import Verifier, verify_math
from .verify.code_sandbox import DockerSandbox, make_sandbox
from .verify.code_verifier import def_name
from .verify.math_equiv import normalize

DEFAULT_DATA = Path("data/processed")
DEFAULT_REPORTS = Path("reports")

LEETCODE_VAL_FRACTION = 0.3

ACCEPTANCE = {  # Phase 1 acceptance criteria
    "gold_accuracy_min": {"gsm8k": 0.999, "math": 0.99, "mbpp": 0.99, "humaneval": 1.0, "leetcode": 0.99},
    "negative_false_positive_max": 0.01,
    "contamination_max": 0,
}


# ------------------------------------------------------------------ check-env

def cmd_check_env(args) -> int:
    info = {
        "axiomserve": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for mod in ("sympy", "datasets", "pytest"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            info[mod] = "NOT INSTALLED"
    info["docker_cli"] = shutil.which("docker") or "not found"
    info["docker_running"] = DockerSandbox.available()
    info["disk_free_gb"] = round(shutil.disk_usage(".").free / 1e9, 1)
    for k, v in info.items():
        print(f"{k:16s} {v}")
    return 0


# --------------------------------------------------------------- prepare-data

def cmd_prepare_data(args) -> int:
    out = Path(args.out)
    seed, vf = args.seed, args.val_fraction
    result: dict[str, dict[str, list[Problem]]] = {}
    notes: dict[str, object] = {}

    print("[1/5] GSM8K ...", flush=True)
    raw = loaders.load_gsm8k()
    tr, d1 = splits.dedupe(loaders.convert(raw["train"], loaders.gsm8k_row, "train"))
    te, d2 = splits.dedupe(loaders.convert(raw["test"], loaders.gsm8k_row, "test"))
    tr, va = splits.split_train_val(tr, vf, seed)
    result["gsm8k"] = {"train": tr, "val": va, "test": te}
    notes["gsm8k_duplicates_removed"] = d1 + d2

    print("[2/5] MATH (7 subjects + MATH-500) ...", flush=True)
    raw = loaders.load_math()
    tr_all = loaders.convert(raw["train"], loaders.math_train_row, "train")
    notes["math_train_without_boxed_answer"] = len(raw["train"]) - len(tr_all)
    tr_all, d1 = splits.dedupe(tr_all)
    te, d2 = splits.dedupe(loaders.convert(raw["test"], loaders.math500_row, "test"))
    leaked = set(splits.overlap(te, tr_all))  # train problems that also appear in test
    tr_all = [p for p in tr_all if p.uid not in leaked]
    notes["math_duplicates_removed"] = d1 + d2
    notes["math_train_removed_for_test_overlap"] = len(leaked)
    tr, va = splits.split_train_val(tr_all, vf, seed)
    result["math"] = {"train": tr, "val": va, "test": te}

    print("[3/5] MBPP ...", flush=True)
    raw = loaders.load_mbpp()
    result["mbpp"] = {
        "train": loaders.convert(raw["train"], loaders.mbpp_row, "train"),
        "val": loaders.convert(raw["validation"], loaders.mbpp_row, "val"),
        "test": loaders.convert(raw["test"], loaders.mbpp_row, "test"),
        "fewshot": loaders.convert(raw["prompt"], loaders.mbpp_row, "fewshot"),
    }
    # drop problems whose official reference is broken (found in Phase 1, see known_issues.py)
    excluded = []
    for split_name, probs in result["mbpp"].items():
        keep = [p for p in probs if p.metadata["task_id"] not in MBPP_BROKEN]
        excluded += [p.uid for p in probs if p.metadata["task_id"] in MBPP_BROKEN]
        result["mbpp"][split_name] = keep
    notes["mbpp_excluded_broken_reference"] = sorted(excluded)

    print("[4/5] HumanEval ...", flush=True)
    raw = loaders.load_humaneval()
    result["humaneval"] = {"test": loaders.convert(raw["test"], loaders.humaneval_row, "test")}

    print("[5/5] LeetCode ...", flush=True)
    raw = loaders.load_leetcode()
    tr, d1 = splits.dedupe(loaders.convert(raw["train"], loaders.leetcode_row, "train"))
    te, d2 = splits.dedupe(loaders.convert(raw["test"], loaders.leetcode_row, "test"))
    # a larger validation share than the math sets: half of val becomes the controller's
    # EVAL slice, and code needs a few hundred eval problems for a meaningful comparison
    # `foo-i` / `foo-ii` are versions of one problem: drop train rows whose family is in test
    test_fams = {leetcode_family(p.uid) for p in te}
    sib = [p.uid for p in tr if leetcode_family(p.uid) in test_fams]
    tr = [p for p in tr if leetcode_family(p.uid) not in test_fams]
    notes["leetcode_removed_sibling_of_test"] = sib
    if sib:
        print(f"  removed {len(sib)} leetcode/train problem(s) that are a version of a test problem")
    tr, va = splits.split_train_val(tr, LEETCODE_VAL_FRACTION, seed, group=leetcode_family)
    result["leetcode"] = {"train": tr, "val": va, "test": te}
    notes["leetcode_duplicates_removed"] = d1 + d2
    excluded = []
    for split_name, probs in result["leetcode"].items():
        excluded += [p.uid for p in probs if p.metadata["task_id"] in LEETCODE_BROKEN]
        result["leetcode"][split_name] = [p for p in probs if p.metadata["task_id"] not in LEETCODE_BROKEN]
    notes["leetcode_excluded_broken_reference"] = sorted(excluded)

    # Remove leaks: any train/val/fewshot problem whose question also appears in that
    # dataset's TEST split is dropped. The test split itself is never changed, so our
    # test numbers stay comparable with published results. (MBPP's official splits
    # contain a few such duplicates.)
    removed: dict[str, dict[str, list[str]]] = {}
    for name, parts in result.items():
        test = parts.get("test", [])
        for split in list(parts):
            if split == "test" or not test:
                continue
            leaked = set(splits.overlap(test, parts[split]))
            if leaked:
                parts[split] = [p for p in parts[split] if p.uid not in leaked]
                removed.setdefault(name, {})[split] = sorted(leaked)
    notes["removed_for_test_overlap"] = removed
    for name, by_split in removed.items():
        for split, uids in by_split.items():
            print(f"  removed {len(uids)} {name}/{split} problem(s) that duplicate a test question: {uids}")

    # contamination: does any test question still appear in train/val? (must be 0)
    contamination = {}
    for name, parts in result.items():
        seen = [p for k, v in parts.items() if k != "test" for p in v]
        contamination[name] = len(splits.overlap(seen, parts.get("test", [])))

    manifest = {"seed": seed, "val_fraction": vf, "datasets": {}, "notes": notes,
                "contamination_test_vs_trainval": contamination}
    for name, parts in result.items():
        manifest["datasets"][name] = {}
        for split, probs in parts.items():
            path = out / name / f"{split}.jsonl"
            digest = store.write_jsonl(path, probs)
            manifest["datasets"][name][split] = {"count": len(probs), "sha256": digest}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("\nSaved to", out.resolve())
    print(f"{'dataset':10s} {'split':8s} {'count':>6s}  sha256")
    for name, parts in manifest["datasets"].items():
        for split, meta in parts.items():
            print(f"{name:10s} {split:8s} {meta['count']:6d}  {meta['sha256'][:12]}")
    print("contamination (should be all 0):", contamination)
    return 0


# ---------------------------------------------------------------- verify-gold

def _wrong_partner(problems: list[Problem], i: int) -> Problem | None:
    """Pick another problem whose gold answer is different (for the negative test).
    LeetCode: never a sibling version of the same problem (`foo-i` vs `foo-ii` share one solution)."""
    n = len(problems)
    me = problems[i]
    for step in range(1, min(n, 50)):
        other = problems[(i + step) % n]
        if me.task == "math":
            if normalize(other.reference_answer) != normalize(me.reference_answer):
                return other
        elif me.dataset == "leetcode":
            if leetcode_family(other.uid) != leetcode_family(me.uid):
                return other
        else:
            return other
    return None


def _as_wrong_code(me: Problem, other: Problem) -> str:
    """The partner's reference, made callable as *this* problem's entry point. For LeetCode we
    rename the partner's method, so the negative test exercises the hidden tests on a wrong
    algorithm instead of failing trivially with AttributeError."""
    code = other.reference_solution or ""
    if me.dataset == "leetcode" and me.entry_point and other.entry_point:
        mine, theirs = def_name(me.entry_point), def_name(other.entry_point)
        code = re.sub(rf"\bdef {re.escape(theirs)}\(", f"def {mine}(", code)
    return code


def _check_math(problems: list[Problem]):
    pos, neg, fails, neg_hits = 0, 0, [], []
    neg_total = 0
    for i, p in enumerate(problems):
        r = verify_math(p, p.reference_solution or "")
        if r.correct:
            pos += 1
        else:
            fails.append({"uid": p.uid, "ref": p.reference_answer, "extracted": r.extracted,
                          "method": r.method})
        other = _wrong_partner(problems, i)
        if other is not None:
            neg_total += 1
            wrong = f"The answer is \\boxed{{{other.reference_answer}}}."
            if verify_math(p, wrong).correct:
                neg += 1
                neg_hits.append({"uid": p.uid, "ref": p.reference_answer,
                                 "wrong_answer": other.reference_answer})
    return pos, fails, neg, neg_total, neg_hits


def _check_code(problems: list[Problem], verifier: Verifier, workers: int):
    def gold(p):
        return verifier.verify(p, f"```python\n{p.reference_solution}\n```")

    def wrong(args):
        p, other = args
        return verifier.verify(p, f"```python\n{_as_wrong_code(p, other)}\n```")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        gold_res = list(ex.map(gold, problems))
        pairs = [(p, _wrong_partner(problems, i)) for i, p in enumerate(problems)]
        neg_res = list(ex.map(wrong, pairs))
    pos = sum(r.correct for r in gold_res)
    fails = [{"uid": p.uid, "status": r.status, "detail": r.detail}
             for p, r in zip(problems, gold_res) if not r.correct]
    neg_hits = [{"uid": p.uid, "wrong_from": o.uid}
                for (p, o), r in zip(pairs, neg_res) if r.correct]
    durations = [r.duration_s for r in gold_res]
    return pos, fails, len(neg_hits), len(pairs), neg_hits, durations


def cmd_verify_gold(args) -> int:
    data = Path(args.data)
    manifest = json.loads((data / "manifest.json").read_text())
    verifier = Verifier(sandbox_backend=args.backend, timeout_s=args.timeout)
    if args.backend == "docker":
        verifier.sandbox.prepare()
    report = {"backend": args.backend, "datasets": {}, "acceptance": {}}
    all_ok = True

    for name in ("gsm8k", "math", "mbpp", "humaneval", "leetcode"):
        if name not in manifest["datasets"] or (args.only and name not in args.only.split(",")):
            continue
        problems: list[Problem] = []
        for split in manifest["datasets"][name]:
            problems += store.load_split(data, name, split)
        if args.limit:
            problems = problems[: args.limit]
        t0 = time.perf_counter()
        print(f"verifying {name:10s} ({len(problems)} problems) ...", flush=True)
        if problems[0].task == "math":
            pos, fails, neg, neg_total, neg_hits = _check_math(problems)
            durations = []
        else:
            pos, fails, neg, neg_total, neg_hits, durations = _check_code(
                problems, verifier, args.workers)
        acc = pos / len(problems)
        fp = neg / max(1, neg_total)
        entry = {
            "n": len(problems), "gold_correct": pos, "gold_accuracy": round(acc, 5),
            "negative_tests": neg_total, "negative_false_positives": neg,
            "false_positive_rate": round(fp, 5),
            "seconds": round(time.perf_counter() - t0, 1),
            "gold_failures": fails[:500], "false_positive_examples": neg_hits[:100],
        }
        if durations:
            entry["sandbox_median_ms"] = round(1000 * statistics.median(durations), 1)
        report["datasets"][name] = entry
        need = ACCEPTANCE["gold_accuracy_min"][name]
        ok = acc >= need and fp <= ACCEPTANCE["negative_false_positive_max"]
        all_ok &= ok
        report["acceptance"][name] = "PASS" if ok else "FAIL"

    contam = manifest.get("contamination_test_vs_trainval", {})
    c_ok = all(v <= ACCEPTANCE["contamination_max"] for v in contam.values())
    report["acceptance"]["contamination"] = "PASS" if c_ok else "FAIL"
    all_ok &= c_ok
    report["acceptance"]["overall"] = "PASS" if all_ok else "FAIL"

    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.only.replace(',', '_')}" if args.only else ""
    path = out / f"phase1_gold_report_{args.backend}{suffix}.json"
    path.write_text(json.dumps(report, indent=2))

    print(f"\n{'dataset':10s} {'n':>6s} {'gold acc':>9s} {'false pos':>10s}  result")
    for name, e in report["datasets"].items():
        print(f"{name:10s} {e['n']:6d} {e['gold_accuracy']:9.4f} "
              f"{e['false_positive_rate']:10.4f}  {report['acceptance'][name]}")
    print(f"contamination: {contam} -> {report['acceptance']['contamination']}")
    print(f"\nOVERALL: {report['acceptance']['overall']}   (report saved to {path})")
    return 0 if all_ok else 1


# -------------------------------------------------------------- sandbox-check

HOSTILE = {
    # name: (program, expected status on docker, expected status on subprocess)
    "normal_pass": ("assert 1 + 1 == 2\nprint('ok')", "passed", "passed"),
    "assert_fail": ("assert 1 + 1 == 3", "failed", "failed"),
    "syntax_error": ("def f(:\n  pass", "syntax_error", "syntax_error"),
    "infinite_loop": ("while True:\n    pass", "timeout", "timeout"),
    "network_access": (
        "import socket\ns = socket.create_connection(('1.1.1.1', 80), timeout=3)\nprint('connected')",
        "failed", None),  # None = not blocked by this backend (documented)
    "write_outside_tmp": ("open('/sandbox/evil.txt', 'w').write('x')", "failed", None),
    "read_host_secrets": (
        "import os\np = os.path.expanduser('~/.ssh')\nassert not os.path.exists(p) or not os.listdir(p)",
        "passed", None),
    "memory_bomb": ("x = bytearray(2 * 1024**3)\nprint(len(x))", "failed", None),
    "fork_bomb": (
        "import os\nfor _ in range(200):\n    if os.fork() == 0:\n        import time; time.sleep(5); os._exit(0)",
        "failed", None),
}


def cmd_sandbox_check(args) -> int:
    if args.backend == "docker":
        if not DockerSandbox.available():
            print("Docker is not running. Start Docker Desktop and try again.")
            return 1
        sb = make_sandbox("docker", timeout_s=args.timeout)
        sb.prepare()
    else:
        sb = make_sandbox("subprocess", timeout_s=args.timeout)
    col = 1 if args.backend == "docker" else 2
    rows, all_ok = [], True
    for name, spec in HOSTILE.items():
        expected = spec[col]
        if expected is None:
            rows.append((name, "-", "skipped (not isolated by this backend)", "SKIP"))
            continue
        r = sb.run(spec[0])
        ok = r.status == expected
        all_ok &= ok
        rows.append((name, expected, f"{r.status} ({r.duration_s:.2f}s)", "PASS" if ok else "FAIL"))
    print(f"backend: {args.backend}\n")
    print(f"{'test':20s} {'expected':14s} {'got':38s} result")
    for r in rows:
        print(f"{r[0]:20s} {r[1]:14s} {r[2]:38s} {r[3]}")
    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


# -------------------------------------------------------------------- Phase 2

def cmd_collect(args) -> int:
    from .traces.backends import make_backend
    from .traces.collect import CollectConfig, collect, parse_selections

    cfg = CollectConfig(
        selections=parse_selections(args.select),
        samples_per_problem=args.samples, max_tokens_math=args.max_tokens_math,
        max_tokens_code=args.max_tokens_code, temperature=args.temperature, top_p=args.top_p,
        logprobs=args.logprobs,
        probe_positions=[int(x) for x in args.probe_positions.split(",") if x],
        shard_size=args.shard_size, seed=args.seed,
    )
    kw = {}
    if args.backend == "vllm":
        kw = {"max_model_len": args.max_model_len, "gpu_memory_utilization": args.gpu_mem,
              "enforce_eager": args.enforce_eager}
    backend = make_backend(args.backend, args.model, seed=args.seed, **kw)
    run = collect(backend, Path(args.data), Path(args.out), cfg)
    t = run["totals"]
    print(f"\nDONE: {t['shards_total']} shards ({t['shards_written_now']} new, {t['shards_skipped']} resumed), "
          f"{t['candidates']} candidates, {t['gen_tokens']} generated tokens, "
          f"{t['gen_tokens_per_s']} tokens/s overall")
    print(f"saved to {Path(args.out).resolve()}")
    return 0


def cmd_label(args) -> int:
    from .traces.label import label_run

    if args.backend == "docker" and not DockerSandbox.available():
        print("Docker is not running. Open Docker Desktop and try again.")
        return 1
    rep = label_run(Path(args.run), Path(args.data), backend=args.backend, workers=args.workers,
                    timeout_s=args.timeout)
    print()
    for ds, e in rep["datasets"].items():
        K = e["samples_per_problem"]
        line = (f"{ds:10s} problems={e['problems']:5d}  pass@1={e['pass@1']:.3f}  "
                f"pass@{K}={e[f'pass@{K}']:.3f}")
        if f"maj@{K}" in e:
            line += f"  maj@{K}={e[f'maj@{K}']:.3f}"
        line += f"  truncated={e['truncated_rate']:.3f}  format={e['format_follow_rate']:.3f}"
        print(line)
        au = e["untrained_signal_auroc"]
        print("           signal AUROC (0.5 = useless): " +
              ", ".join(f"{k}={v}" for k, v in au.items()))
        if "probe_curve" in e:
            curve = "  ".join(f"{c['stop_after_tokens']}:{c['forced_answer_accuracy']:.2f}" for c in e["probe_curve"])
            print(f"           forced-answer accuracy by tokens used: {curve}")
            o = e["oracle_early_stop"]
            print(f"           oracle early stop: {o['could_stop_early_fraction']:.0%} of correct answers "
                  f"could stop early, saving {o['token_savings_on_correct_answers']:.0%} of their tokens")
    lab = rep["labeling"]
    print(f"\nschema errors: {lab['schema_errors']}   labeling time: {lab['seconds']}s")
    print("acceptance:", rep["acceptance"])
    print(f"report saved to {Path(args.run) / 'phase2_report.json'}")
    return 0 if rep["acceptance"]["overall"] == "PASS" else 1


def cmd_compare_manifests(args) -> int:
    a = json.loads(Path(args.a).read_text())["datasets"]
    b = json.loads(Path(args.b).read_text())["datasets"]
    same = True
    for ds in sorted(set(a) | set(b)):
        for split in sorted(set(a.get(ds, {})) | set(b.get(ds, {}))):
            x, y = a.get(ds, {}).get(split), b.get(ds, {}).get(split)
            ok = x is not None and y is not None and x["sha256"] == y["sha256"]
            same &= ok
            print(f"{ds:10s} {split:8s} {'IDENTICAL' if ok else 'DIFFERENT'}")
    print("\nRESULT:", "byte-identical datasets" if same else "datasets differ")
    return 0 if same else 1


# -------------------------------------------------------------------- Phase 3

def _fmt(x, pct=False):
    if x is None:
        return "  n/a"
    return f"{x:6.1%}" if pct else f"{x:.3f}"


def cmd_train_controller(args) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed. Run:  uv sync --extra ml")
        return 1
    from .controller.pipeline import run_phase3

    rep = run_phase3([Path(r) for r in args.run], Path(args.out), seed=args.seed)
    print("\n=== prediction quality on held-out EVAL problems (AUROC: 0.5 = coin flip, 1.0 = perfect) ===")
    print(f"{'dataset':9s} {'MLP stop@finish':>16s} {'linear':>8s} {'best raw signal':>22s} "
          f"{'MLP stop (all ckpts)':>21s} {'ECE':>6s}")
    for ds, d in rep["predictors"]["mlp"]["per_dataset"].items():
        lin = rep["predictors"]["linear"]["per_dataset"][ds]["stop_at_finish"]["auroc"]
        sig = d.get("single_signal_at_finish") or {}
        print(f"{ds:9s} {_fmt(d['stop_at_finish']['auroc']):>16s} {_fmt(lin):>8s} "
              f"{(sig.get('signal', '-') + ' ' + _fmt(sig.get('auroc'))):>22s} "
              f"{_fmt(d['stop_all_checkpoints']['auroc']):>21s} {_fmt(d['stop_all_checkpoints']['ece']):>6s}")

    print("\n=== compute savings vs fixed-budget baselines, held-out EVAL problems (95% bootstrap CIs) ===")
    print("(each adaptive policy's threshold is chosen on CALIB problems to reach the baseline's accuracy)")
    for ds, pol in rep["policies"].items():
        print(f"\n{ds}  ({pol['eval_problems']} eval problems)")
        base = {p["name"]: p for p in pol["baselines_eval"]}
        print(f"  {'policy':17s} {'vs':11s} {'acc change (CI)':>24s} {'tokens saved (CI)':>27s}")
        is_code = ds in CODE_DATASETS          # majority vote over programs is meaningless
        shown = 0
        for c in pol["bootstrap_95ci"]:
            if c["vs"] not in ("majority@3", "majority@4", "rerank@4") or (
                    is_code and c["vs"].startswith("majority")):
                continue
            shown += 1
            lo, hi = c["accuracy_diff_95ci"]
            slo, shi = c["token_savings_95ci"]
            name = "AxiomServe" if c["family"] == "learned-adaptive" else "single-signal"
            print(f"  {name:17s} {c['vs']:11s} {c['accuracy_diff']:+7.1%} [{lo:+6.1%},{hi:+6.1%}] "
                  f"{c['token_savings']:9.1%} [{slo:6.1%},{shi:6.1%}]")
        if is_code and not shown:
            print("  (no threshold reached rerank@4 accuracy on CALIB - see train-policy for budget-matched results)")
        line = "  ".join(f"{n} {base[n]['accuracy']:.1%}/{base[n]['tokens_per_problem']:.0f}t"
                         for n in ("fixed@1", "majority@4", "rerank@4", "oracle") if n in base)
        print(f"  baselines (accuracy/tokens): {line}")
    print("\nacceptance:", rep["acceptance"])
    print(f"report saved to {Path(args.out) / 'phase3_report.json'}")
    return 0 if rep["acceptance"]["overall"] == "PASS" else 1


# -------------------------------------------------------------------- Phase 4

def cmd_kernel_bench(args) -> int:
    from .gpu.entropy_kernel import benchmark

    res = benchmark(rows=args.rows)
    print(json.dumps(res, indent=2))
    return 0


def cmd_reencode(args) -> int:
    from .gpu.entropy_kernel import benchmark
    from .traces.reencode import Reencoder, reencode_run

    enc = Reencoder(args.model, layers=args.layers, stats_backend=args.stats_backend)
    print(f"model {args.model} on {enc.device}, layers {enc.layers} of {enc.info['num_hidden_layers']}")
    out = Path(args.out) if args.out else Path(args.run) / "reencode"
    s = reencode_run(Path(args.run), Path(args.data), out, enc, max_batch_tokens=args.max_batch_tokens,
                     limit_shards=args.limit_shards)
    if "kernel_benchmark" not in s:
        s["kernel_benchmark"] = benchmark()
        (out / "reencode.json").write_text(json.dumps(s, indent=2))
    t = s["totals"]
    print(f"\nDONE: {t['shards']}/{t['shards_expected']} shards, {t['tokens']} tokens, {t['tokens_per_s']} tokens/s")
    print(f"prompt length mismatches: {t['prompt_len_mismatches']}   "
          f"median |logprob(teacher-forced) - logprob(vLLM)|: {t['lp_abs_diff_median_of_shards']}")
    kb = s["kernel_benchmark"]
    if "skipped" not in kb:
        print(f"Triton kernel: {kb['triton_ms']} ms vs PyTorch {kb['torch_ms']} ms (x{kb['speedup']}), "
              f"extra memory {kb['triton_extra_peak_mb']} MB vs {kb['torch_extra_peak_mb']} MB, "
              f"max error {kb['max_abs_err_entropy']:.2e}")
    print("acceptance:", {k: "PASS" if v else "FAIL" for k, v in s["acceptance"].items()})
    return 0 if all(s["acceptance"].values()) else 1


def _reencode_dirs(args) -> list[Path]:
    """--reencode given: use those folders. Otherwise <run>/reencode for every run that has one."""
    if args.reencode:
        return [Path(d) for d in args.reencode]
    found = [Path(r) / "reencode" for r in args.run if (Path(r) / "reencode").exists()]
    return found or [Path(args.run[0]) / "reencode"]


def cmd_train_controller_v2(args) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed. Run:  uv sync --extra ml")
        return 1
    from .controller.phase4 import run_phase4

    reenc = _reencode_dirs(args)
    rep = run_phase4([Path(r) for r in args.run], reenc, Path(args.out), seed=args.seed)
    names = {"v1": "v1 (Phase 3)", "v2": "v2", "free": "probe-free", "seq": "GRU"}
    quality = rep["prediction_quality_eval"]
    cols = ["v1", "v2", "free", "seq"] + [k for k in next(iter(quality.values())) if k.startswith("probe_L")]
    header = f"{'dataset':9s}" + "".join(f"{names.get(c, 'hidden ' + c[6:]):>15s}" for c in cols)
    print("\n=== prediction quality on EVAL problems: AUROC of 'is the finished answer correct?' ===")
    print(header)
    for ds, q in quality.items():
        print(f"{ds:9s}" + "".join(f"{_fmt(q[c]['stop_at_finish_auroc']):>15s}" for c in cols))
    print("\n=== the same, at EVERY checkpoint (the early-stopping question) ===")
    print(header)
    for ds, q in quality.items():
        print(f"{ds:9s}" + "".join(f"{_fmt(q[c]['stop_all_checkpoints']['auroc']):>15s}" for c in cols))

    print("\n=== tokens saved vs fixed-budget baselines (EVAL, 95% bootstrap CIs) ===")
    for ds, pol in rep["policies"].items():
        print(f"\n{ds}  ({pol['eval_problems']} eval problems)")
        print(f"  {'controller':14s} {'vs':11s} {'acc change (CI)':>24s} {'tokens saved (CI)':>27s}")
        for r in pol["vs_baselines"]:
            if r.get("matched") is None:
                print(f"  {names[r['family']]:14s} {r['vs']:11s}   (no setting reached the baseline accuracy on calib)")
                continue
            lo, hi = r["accuracy_diff_95ci"]
            slo, shi = r["token_savings_95ci"]
            print(f"  {names[r['family']]:14s} {r['vs']:11s} {r['accuracy_diff']:+7.1%} [{lo:+6.1%},{hi:+6.1%}] "
                  f"{r['token_savings']:9.1%} [{slo:6.1%},{shi:6.1%}]")
        for r in pol["vs_v1"]:
            slo, shi = r["token_savings_95ci"]
            lo, hi = r["accuracy_diff_95ci"]
            print(f"  -> {names[r['family']]} vs v1 (both at {r['at_accuracy_of']} accuracy): "
                  f"{r['token_savings']:+.1%} tokens saved [{slo:+.1%},{shi:+.1%}], "
                  f"accuracy {r['accuracy_diff']:+.1%} [{lo:+.1%},{hi:+.1%}]")
    print("\nacceptance:", rep["acceptance"])
    print(f"report saved to {Path(args.out) / 'phase4_report.json'}")
    return 0 if rep["acceptance"]["overall"] == "PASS" else 1


# -------------------------------------------------------------------- Phase 5

FAMILY_LABELS = {"baseline": "fixed baselines", "threshold:v1": "Phase 3 (v1 thresholds)",
                 "threshold:v2": "Phase 4 v2 thresholds", "threshold:free": "Phase 4 probe-free thr.",
                 "threshold:seq": "Phase 4 GRU thresholds", "voc:v1": "Phase 5 VOC + v1",
                 "voc:v2": "Phase 5 VOC + v2", "voc:free": "Phase 5 VOC + probe-free",
                 "voc:seq": "Phase 5 VOC + GRU", "routed": "ROUTED (final system)"}


def _ci(c, pct=True):
    if not c:
        return "      n/a      "
    return f"[{c[0]:+.1%},{c[1]:+.1%}]" if pct else f"[{c[0]:+.3f},{c[1]:+.3f}]"


def cmd_train_policy(args) -> int:
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch is not installed. Run:  uv sync --extra ml")
        return 1
    from .controller.phase5 import run_phase5

    reenc = _reencode_dirs(args)
    fams = tuple(args.families.split(","))
    rep = run_phase5([Path(r) for r in args.run], reenc, Path(args.out), seed=args.seed, n_boot=args.n_boot,
                     families=fams)
    print_phase5(rep, Path(args.out))
    return 0 if rep["acceptance"]["overall"] == "PASS" else 1


def print_phase5(rep: dict, out: Path) -> None:
    for ds, d in rep["datasets"].items():
        bkey = list(d["budgets"])[-1]
        tkey = list(d["targets"])[0]
        print(f"\n=== {ds}: {d['eval_problems']} eval problems | reference: {bkey} = "
              f"{d['targets'][tkey]:.1%} accuracy at {d['budgets'][bkey]:.0f} tokens ===")
        print(f"  {'policy family':26s} {'acc at same budget':>18s} {'vs Phase 3 (CI)':>18s} "
              f"{'tokens to reach':>16s} {'saved vs ' + bkey + ' (CI*)':>26s} {'curve area':>11s} "
              f"{'area vs Phase 3 (CI)':>24s}")
        for name, f in d["families"].items():
            acc = f["acc_at"][bkey]
            tok = f["tokens_at"][tkey]
            sav = f["vs_baseline"]["tokens_saving_vs_ref_ci"][tkey]
            tok_s = f"{tok:9.0f}" if tok == tok else "  not reached"
            sav_s = (f"{1 - tok / d['budgets'][bkey]:6.1%} {_ci(sav)}") if tok == tok else "             -"
            ref = "      (reference)" if name == "threshold:v1" else _ci(f["vs_phase3"]["acc_at_diff_vs_ref_ci"][bkey])
            ac = f["vs_phase3"]["area_diff_vs_ref_ci"]
            ac_s = "(reference)" if name == "threshold:v1" else (f"[{ac[0]:+.4f},{ac[1]:+.4f}]" if ac else "n/a")
            print(f"  {FAMILY_LABELS.get(name, name):26s} {acc:18.1%} {ref:>18s} {tok_s:>16s} {sav_s:>26s} "
                  f"{f['area']:11.4f} {ac_s:>24s}")
        print("  * CI over the bootstrap resamples in which the family reaches the target accuracy")
        r = d["routing"]
        op = d["operating_point"]
        print(f"  routing (chosen on TRAIN problems): {r['chosen']}   "
              f"[train areas: " + ", ".join(f"{k}={v}" for k, v in r["train_area"].items()) + "]")
        c, e = op["chosen_on_train"], op["measured_on_eval"]
        print(f"  operating point (chosen on TRAIN): {c['setting']} -> EVAL: {e['accuracy']:.1%} accuracy with "
              f"{e['tokens']:.0f} tokens vs {e['baseline']} {e['baseline_accuracy']:.1%} with "
              f"{e['baseline_tokens']:.0f} tokens")
        lo, hi = e["accuracy_diff_95ci"]
        slo, shi = e["token_savings_95ci"]
        print(f"      -> tokens saved {e['token_savings']:.1%} [{slo:.1%}, {shi:.1%}], "
              f"accuracy change {e['accuracy'] - e['baseline_accuracy']:+.1%} [{lo:+.1%}, {hi:+.1%}]")
    print("\nacceptance:", rep["acceptance"])
    print(f"policy saved to {out / 'policy.json'}; report: {out / 'phase5_report.json'}")


# ------------------------------------------------------------------------ main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="axiom", description="AxiomServe command line")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-env", help="print environment info").set_defaults(fn=cmd_check_env)

    p = sub.add_parser("prepare-data", help="download + split datasets")
    p.add_argument("--out", default=str(DEFAULT_DATA))
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.set_defaults(fn=cmd_prepare_data)

    p = sub.add_parser("verify-gold", help="sanity-check verifiers on gold + wrong answers")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--reports", default=str(DEFAULT_REPORTS))
    p.add_argument("--backend", choices=["subprocess", "docker"], default="subprocess")
    p.add_argument("--timeout", type=float, default=10.0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only check the first N per dataset")
    p.add_argument("--only", default="", help="comma-separated datasets to check, e.g. 'leetcode' (default: all)")
    p.set_defaults(fn=cmd_verify_gold)

    p = sub.add_parser("sandbox-check", help="run hostile programs against the sandbox")
    p.add_argument("--backend", choices=["subprocess", "docker"], default="docker")
    p.add_argument("--timeout", type=float, default=5.0)
    p.set_defaults(fn=cmd_sandbox_check)

    p = sub.add_parser("collect", help="Phase 2: run the LLM and save traces")
    p.add_argument("--backend", choices=["vllm", "hf", "fake"], default="vllm")
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--out", required=True, help="run folder, e.g. runs/pilot")
    p.add_argument("--select", default="gsm8k:train:150,math:train:150,mbpp:train:100",
                   help="dataset:split:count,... (count 0 = all)")
    p.add_argument("--samples", type=int, default=4, help="answers sampled per problem (K)")
    p.add_argument("--max-tokens-math", type=int, default=1024)
    p.add_argument("--max-tokens-code", type=int, default=768)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--logprobs", type=int, default=5, help="top-k log-probabilities kept per token")
    p.add_argument("--probe-positions", default="32,64,128,256,384,512,768")
    p.add_argument("--shard-size", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-mem", type=float, default=0.85, help="fraction of GPU memory vLLM may use")
    p.add_argument("--enforce-eager", action="store_true",
                   help="vLLM: skip CUDA-graph capture (slower, but avoids startup crashes on some GPUs)")
    p.set_defaults(fn=cmd_collect)

    p = sub.add_parser("label", help="Phase 2: verify collected traces and write the report")
    p.add_argument("--run", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--backend", choices=["subprocess", "docker"], default="docker")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--timeout", type=float, default=10.0)
    p.set_defaults(fn=cmd_label)

    p = sub.add_parser("compare-manifests", help="check two dataset builds are identical")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(fn=cmd_compare_manifests)

    p = sub.add_parser("train-controller", help="Phase 3: train + evaluate the learned controller")
    p.add_argument("--run", nargs="+", required=True, help="one or more labeled run folders")
    p.add_argument("--out", default="models/controller_v1")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_train_controller)

    p = sub.add_parser("reencode", help="Phase 4 (GPU): hidden states + exact entropy for every answer")
    p.add_argument("--run", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--layers", default="mid,last", help="hidden layers to keep, e.g. 'mid,last' or '14,28'")
    p.add_argument("--out", default=None, help="default: <run>/reencode")
    p.add_argument("--max-batch-tokens", type=int, default=8192)
    p.add_argument("--stats-backend", choices=["auto", "triton", "torch"], default="auto")
    p.add_argument("--limit-shards", type=int, default=None, help="only the first N shards (smoke test)")
    p.set_defaults(fn=cmd_reencode)

    p = sub.add_parser("kernel-bench", help="Phase 4 (GPU): Triton vs PyTorch entropy benchmark")
    p.add_argument("--rows", type=int, default=2048)
    p.set_defaults(fn=cmd_kernel_bench)

    p = sub.add_parser("train-controller-v2", help="Phase 4: hidden-state probes + controller v2 + comparison")
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--reencode", nargs="+", default=None, help="default: <run>/reencode of every run")
    p.add_argument("--out", default="models/controller_v2")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_train_controller_v2)

    p = sub.add_parser("train-policy", help="Phase 5: value-of-compute policy + routing + budget-matched eval")
    p.add_argument("--run", nargs="+", required=True)
    p.add_argument("--reencode", nargs="+", default=None,
                   help="default: <run>/reencode of every run (optional)")
    p.add_argument("--out", default="models/policy_v1")
    p.add_argument("--families", default="v1,v2,free,seq", help="controllers to use (v1 needs no re-encode)")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_train_policy)

    from .engine.commands import add_parsers as add_phase6_parsers

    add_phase6_parsers(sub)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
