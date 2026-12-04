Scheduler knobs re-tuned per deadline on CALIB problems with the measured T4 costs; evaluated on TEST problems, 5 seeds x 600 s, 95% t-intervals, paired by seed.

| deadlines | knobs (axiom) | knobs (fixed1-edf) | load | fixed1-edf | axiom | axiom vs EDF [95% CI] | accuracy (axiom / EDF) |
|---|---|---|---|---|---|---|---|
| slo x1 | {'price_mult': 10.0, 'elasticity': 1.0, 'switch_pressure': 0.0} | {'shed_factor': 1.0} | 0.75x | 2392 | 2392 | +0.0% [+0.0, +0.0] | 0.421 / 0.421 |
| slo x1 | {'price_mult': 10.0, 'elasticity': 1.0, 'switch_pressure': 0.0} | {'shed_factor': 1.0} | 1.5x | 3458 | 3458 | +0.0% [+0.0, +0.0] | 0.398 / 0.398 |
| slo x2 | {'price_mult': 3.0, 'elasticity': 1.0, 'switch_pressure': 0.0, 'deadline_stop': True, 'shed_factor': 1.5} | {'shed_factor': 1.5} | 0.75x | 2156 | 2156 | +0.0% [+0.0, +0.0] | 0.421 / 0.421 |
| slo x2 | {'price_mult': 3.0, 'elasticity': 1.0, 'switch_pressure': 0.0, 'deadline_stop': True, 'shed_factor': 1.5} | {'shed_factor': 1.5} | 1.5x | 3349 | 3349 | +0.0% [+0.0, +0.0] | 0.402 / 0.402 |
| slo x4 | {'price_mult': 1.0, 'elasticity': 1.0, 'switch_pressure': 0.0} | {'shed_factor': 1.0} | 0.75x | 1797 | 1797 | +0.0% [+0.0, +0.0] | 0.421 / 0.421 |
| slo x4 | {'price_mult': 1.0, 'elasticity': 1.0, 'switch_pressure': 0.0} | {'shed_factor': 1.0} | 1.5x | 3109 | 3109 | +0.0% [+0.0, +0.0] | 0.409 / 0.409 |
