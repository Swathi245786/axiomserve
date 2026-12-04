"""Generate grafana/dashboards/axiomserve.json (run: python deploy/grafana/make_dashboard.py).

Kept as code so the dashboard is reviewable and the queries live in one place. Works for Docker Compose
(one replica) and Kubernetes (one series per pod; `count(axiom_uptime_seconds)` = replicas).
"""
import json
from pathlib import Path

# Categorical colors in fixed order (validated palette used for the project's plots).
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
DS = {"type": "prometheus", "uid": "prometheus"}
REPLICAS = "count(axiom_uptime_seconds)"


def target(expr, legend, ref):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "range": True}


def stat(pid, title, expr, unit, x, desc, decimals=0):
    return {"id": pid, "type": "stat", "title": title, "description": desc, "datasource": DS,
            "gridPos": {"h": 4, "w": 4, "x": x, "y": 0},
            "fieldConfig": {"defaults": {"unit": unit, "decimals": decimals, "color": {"mode": "fixed",
                                                                                       "fixedColor": C[0]}},
                            "overrides": []},
            "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "none", "graphMode": "area",
                        "textMode": "value"},
            "targets": [target(expr, title, "A")]}


def series(pid, title, exprs, unit, x, y, w=12, h=8, desc="", stack=False):
    overrides = [{"matcher": {"id": "byName", "options": legend},
                  "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": C[i % len(C)]}}]}
                 for i, (_, legend) in enumerate(exprs) if "{{" not in legend]
    return {"id": pid, "type": "timeseries", "title": title, "description": desc, "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "fieldConfig": {"defaults": {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 0,
                                                                  "showPoints": "never",
                                                                  "stacking": {"mode": "normal" if stack
                                                                               else "none"}},
                                         "color": {"mode": "palette-classic"}},
                            "overrides": overrides},
            "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                        "tooltip": {"mode": "multi", "sort": "none"}},
            "targets": [target(e, legend, chr(65 + i)) for i, (e, legend) in enumerate(exprs)]}


def q(metric_rate):
    return f"histogram_quantile({metric_rate}, sum by (le) (rate(axiom_request_latency_seconds_bucket[1m])))"


panels = [
    stat(1, "Goodput / GPU-hour", f"sum(rate(axiom_on_time_correct_total[2m])) * 3600 / {REPLICAS}", "short", 0,
         "On-time AND verified-correct answers per GPU-hour (the project's main metric), per replica."),
    stat(2, "Requests / s", "sum(rate(axiom_requests_total[1m]))", "reqps", 4, "Arrivals over the last minute.", 2),
    stat(3, "Accuracy (graded)", "sum(increase(axiom_correct_total[5m])) / clamp_min(sum(increase("
         "axiom_graded_total[5m])), 1)", "percentunit", 8, "Correct / graded answers (replay knows the label).", 1),
    stat(4, "p90 latency", q(0.9), "s", 12, "90th percentile end-to-end latency (2 m window).", 1),
    stat(5, "Queue (all pods)", "sum(axiom_queue_length)", "short", 16,
         "Requests waiting for a batch slot: the autoscaling signal."),
    stat(6, "Replicas", REPLICAS, "short", 20, "Serving pods reporting metrics."),
    series(7, "Queue length per pod (autoscaling signal)",
           [("axiom_queue_length", "{{pod}}{{instance}}")], "short", 0, 4,
           desc="KEDA scales on sum(axiom_queue_length) / replicas (see deploy/k8s/keda-scaledobject.yaml)."),
    series(8, "Batch occupancy per pod", [("axiom_active_answers / axiom_max_batch", "{{pod}}{{instance}}")],
           "percentunit", 12, 4, desc="Active answers / max batch."),
    series(9, "Latency", [(q(0.5), "p50"), (q(0.9), "p90"), (q(0.99), "p99")], "s", 0, 12),
    series(10, "Outcomes / s", [("sum(rate(axiom_on_time_correct_total[1m]))", "on time & correct"),
                                ("sum(rate(axiom_answered_total[1m]))", "answered"),
                                ("sum(rate(axiom_shed_total[1m]))", "shed (deadline impossible)")],
           "reqps", 12, 12),
    series(11, "Adaptive compute: answers drawn per request",
           [("sum(rate(axiom_answers_drawn_total[2m])) / clamp_min(sum(rate(axiom_answered_total[2m])), 1e-9)",
             "answers / request")], "short", 0, 20,
           desc="1 = single answer; up to 4 when the controller buys more answers."),
    series(12, "Price multiplier (load-dependent)", [("axiom_price_multiplier", "{{pod}}{{instance}}")],
           "short", 12, 20, desc="10^(elasticity x queued / max_batch): compute gets pricier under load."),
    series(13, "Generated tokens / s", [("sum(rate(axiom_tokens_total[1m]))", "tokens / s")], "short", 0, 28),
    series(14, "KV cache and preemptions", [("sum(axiom_kv_tokens_used)", "KV tokens in use"),
                                            ("sum(rate(axiom_preemptions_total[1m])) * 60", "preemptions / min")],
           "short", 12, 28),
]

dash = {"uid": "axiomserve", "title": "AxiomServe", "tags": ["axiomserve"], "timezone": "browser",
        "schemaVersion": 39, "version": 1, "refresh": "5s", "time": {"from": "now-15m", "to": "now"},
        "panels": panels, "templating": {"list": []}, "annotations": {"list": []}}
out = Path(__file__).parent / "dashboards" / "axiomserve.json"
text = json.dumps(dash, indent=1) + "\n"
out.write_text(text)
(Path(__file__).parents[1] / "k8s" / "monitoring" / "axiomserve.json").write_text(text)   # Kubernetes copy
print(f"wrote {out} ({len(panels)} panels)")
