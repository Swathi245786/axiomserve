Capacity (fixed@1, saturated): 2.314 requests/s; 5 workload seeds x 600 s per cell; 95% t-intervals over seeds; 'vs EDF' is paired by seed.

| study | load | mode | goodput / GPU-h [95% CI] | vs fixed1-edf [95% CI] | accuracy (answered) | p90 latency (s) | shed | preemptions |
|---|---|---|---|---|---|---|---|---|
| slo x4 | 0.75x | fixed1-edf | 1797 [1718, 1875] |  | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x4 | 0.75x | axiom | 1797 [1718, 1875] | +0.0% [+0.0, +0.0] | 0.421 | 24.2 | 0.0 | 0.0 |
| slo x4 | 1.5x | fixed1-edf | 3109 [2978, 3240] |  | 0.409 | 236.9 | 192.2 | 0.0 |
| slo x4 | 1.5x | axiom | 3109 [2978, 3240] | +0.0% [+0.0, +0.0] | 0.409 | 236.9 | 192.2 | 0.0 |
