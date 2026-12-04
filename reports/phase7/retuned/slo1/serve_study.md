Capacity (fixed@1, saturated): 2.314 requests/s; 5 workload seeds x 600 s per cell; 95% t-intervals over seeds; 'vs EDF' is paired by seed.

| study | load | mode | goodput / GPU-h [95% CI] | vs fixed1-edf [95% CI] | accuracy (answered) | p90 latency (s) | shed | preemptions |
|---|---|---|---|---|---|---|---|---|
| slo x1 | 0.75x | fixed1-edf | 2392 [2286, 2496] |  | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x1 | 0.75x | axiom | 2392 [2286, 2496] | +0.0% [+0.0, +0.0] | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x1 | 1.5x | fixed1-edf | 3458 [3304, 3612] |  | 0.398 | 57.4 | 410.2 | 0.0 |
| slo x1 | 1.5x | axiom | 3458 [3304, 3612] | +0.0% [+0.0, +0.0] | 0.398 | 57.4 | 410.2 | 0.0 |
