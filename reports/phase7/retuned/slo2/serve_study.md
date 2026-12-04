Capacity (fixed@1, saturated): 2.314 requests/s; 5 workload seeds x 600 s per cell; 95% t-intervals over seeds; 'vs EDF' is paired by seed.

| study | load | mode | goodput / GPU-h [95% CI] | vs fixed1-edf [95% CI] | accuracy (answered) | p90 latency (s) | shed | preemptions |
|---|---|---|---|---|---|---|---|---|
| slo x2 | 0.75x | fixed1-edf | 2156 [2062, 2250] |  | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x2 | 0.75x | axiom | 2156 [2062, 2250] | +0.0% [+0.0, +0.0] | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x2 | 1.5x | fixed1-edf | 3349 [3242, 3457] |  | 0.402 | 99.8 | 368.2 | 0.0 |
| slo x2 | 1.5x | axiom | 3349 [3242, 3457] | +0.0% [+0.0, +0.0] | 0.402 | 99.8 | 368.2 | 0.0 |
