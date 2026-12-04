"""Problems whose OFFICIAL reference is broken, found by `axiom verify-gold` in Phase 1.

If a problem's own reference solution fails its own tests, then a model answer that is
actually correct could be labeled "wrong". Wrong labels would poison the controller's
training data, so these problems are excluded from every split (including test), and the
exclusion is recorded in manifest.json so results stay transparent.

MATH problems whose reference answer is empty (`\\boxed{}`) are dropped automatically in
`loaders.math_train_row`, so they need no list here.
"""

# LeetCodeDataset task_ids (e.g. "two-sum") whose reference fails its own tests in our sandbox.
# From `axiom verify-gold --backend docker --only leetcode` (Dec 2026): 26 of 2,864 references
# cannot pass under our limits (10 s, 1 CPU, 1 GB), mostly exhaustive search on large tests.
LEETCODE_BROKEN: dict[str, str] = {
    "check-if-an-original-string-exists-given-two-encoded-strings": "too slow for 10 s on 1 CPU",
    "closest-subsequence-sum": "too slow for 10 s on 1 CPU",
    "coin-change": "killed in the sandbox (memory/recursion)",
    "confusing-number-ii": "too slow for 10 s on 1 CPU",
    "count-primes": "too slow for 10 s on 1 CPU",
    "find-the-minimum-cost-array-permutation": "too slow for 10 s on 1 CPU",
    "find-the-number-of-subsequences-with-equal-gcd": "too slow for 10 s on 1 CPU",
    "flip-game-ii": "too slow for 10 s on 1 CPU",
    "last-stone-weight-ii": "killed in the sandbox (memory/recursion)",
    "letter-tile-possibilities": "too slow for 10 s on 1 CPU",
    "maximum-and-sum-of-array": "too slow for 10 s on 1 CPU",
    "maximum-average-pass-ratio": "fails its own tests in the sandbox (AssertionError)",
    "maximum-length-of-a-concatenated-string-with-unique-characters": "killed in the sandbox (memory/recursion)",
    "maximum-path-quality-of-a-graph": "too slow for 10 s on 1 CPU",
    "minimum-knight-moves": "too slow for 10 s on 1 CPU",
    "minimum-number-of-work-sessions-to-finish-the-tasks": "too slow for 10 s on 1 CPU",
    "minimum-time-to-kill-all-monsters": "too slow for 10 s on 1 CPU",
    "minimum-xor-sum-of-two-arrays": "too slow for 10 s on 1 CPU",
    "next-greater-numerically-balanced-number": "too slow for 10 s on 1 CPU",
    "number-of-ways-to-wear-different-hats-to-each-other": "too slow for 10 s on 1 CPU",
    "path-with-maximum-gold": "too slow for 10 s on 1 CPU",
    "selling-pieces-of-wood": "too slow for 10 s on 1 CPU",
    "special-permutations": "too slow for 10 s on 1 CPU",
    "stickers-to-spell-word": "killed in the sandbox (memory/recursion)",
    "sudoku-solver": "too slow for 10 s on 1 CPU",
    "unique-paths-iii": "too slow for 10 s on 1 CPU",
}

MBPP_BROKEN: dict[int, str] = {
    180: "reference solution fails its own assert (AssertionError in Phase 1)",
    367: "tests use a `Node` class the dataset never defines",
    493: "reference solution fails its own assert (AssertionError in Phase 1)",
    927: "tests use a `Node` class the dataset never defines",
}
