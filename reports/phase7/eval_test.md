### gsm8k (1319 test problems; reference = majority@4)

| method | accuracy [95% CI] | tokens / problem | accuracy vs majority@4 | tokens saved vs majority@4 | accuracy vs fixed@1 |
|---|---|---|---|---|---|
| fixed@1 | 0.713 [0.693, 0.733] | 296 | -0.071 [-0.080, -0.062] | +75.0% [+75.0%, +75.0%] | +0.000 |
| majority@2 | 0.713 [0.693, 0.733] | 592 | -0.071 [-0.080, -0.062] | +50.0% [+50.0%, +50.0%] | +0.000 |
| majority@4 | 0.784 [0.762, 0.805] | 1183 | +0.000 [+0.000, +0.000] | +0.0% [+0.0%, +0.0%] | +0.071 |
| budget@256 | 0.554 [0.533, 0.576] | 239 | -0.230 [-0.248, -0.212] | +79.8% [+79.5%, +80.1%] | -0.159 |
| budget@512 | 0.711 [0.691, 0.731] | 289 | -0.073 [-0.083, -0.064] | +75.6% [+75.4%, +75.8%] | -0.003 |
| oracle | 0.916 [0.901, 0.931] | 174 | +0.132 [+0.116, +0.149] | +85.2% [+84.8%, +85.7%] | +0.203 |
| **axiom** | 0.793 [0.771, 0.815] | 745 | +0.009 [+0.001, +0.018] | +37.1% [+35.8%, +38.3%] | +0.080 |
| axiom lambda x0.3 | 0.794 [0.771, 0.816] | 837 | +0.010 [+0.001, +0.018] | +29.3% [+28.0%, +30.6%] | +0.081 |
| axiom lambda x3 | 0.775 [0.752, 0.796] | 588 | -0.009 [-0.019, +0.001] | +50.3% [+48.8%, +51.7%] | +0.062 |
| -calibration | 0.794 [0.771, 0.815] | 764 | +0.010 [+0.002, +0.018] | +35.4% [+34.3%, +36.6%] | +0.081 |
| -early-stop | 0.790 [0.767, 0.812] | 752 | +0.006 [-0.002, +0.014] | +36.5% [+35.2%, +37.7%] | +0.077 |
| -branching | 0.716 [0.696, 0.736] | 293 | -0.068 [-0.077, -0.059] | +75.3% [+75.2%, +75.4%] | +0.003 |

Matched budget (upper hull of each family): accuracy at AxiomServe's 745 tokens, and tokens needed to match majority@4 (0.7841):

| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost | tokens to match the reference |
|---|---|---|---|
| classic (fixed@1, best@2..4) | 296 | 0.749 | 1183.3 |
| token budget@B | 136 | 0.713 | never |
| AxiomServe (lambda dial) | 412 | 0.793 | 666.6 |
| threshold policy (no gain model) | 324 | 0.788 | 707.8 |
| features: v1 | 330 | 0.784 | 746.0 |
| features: v2 | 330 | 0.790 | 690.3 |
| features: free | 324 | 0.788 | 707.8 |
| features: seq | 327 | 0.782 | 766.1 |

### humaneval (164 test problems; reference = rerank@4)

| method | accuracy [95% CI] | tokens / problem | accuracy vs rerank@4 | tokens saved vs rerank@4 | accuracy vs fixed@1 |
|---|---|---|---|---|---|
| fixed@1 | 0.550 [0.485, 0.614] | 187 | -0.041 [-0.084, +0.002] | +75.0% [+75.0%, +75.0%] | +0.000 |
| rerank@2 | 0.575 [0.506, 0.640] | 375 | -0.017 [-0.046, +0.014] | +50.0% [+50.0%, +50.0%] | +0.024 |
| rerank@4 | 0.592 [0.518, 0.665] | 750 | +0.000 [+0.000, +0.000] | +0.0% [+0.0%, +0.0%] | +0.041 |
| budget@256 | 0.471 [0.408, 0.535] | 170 | -0.120 [-0.172, -0.069] | +77.3% [+76.5%, +78.2%] | -0.079 |
| budget@512 | 0.544 [0.480, 0.608] | 186 | -0.047 [-0.091, -0.003] | +75.2% [+75.0%, +75.6%] | -0.006 |
| oracle | 0.756 [0.689, 0.817] | 170 | +0.165 [+0.110, +0.226] | +77.3% [+76.3%, +78.3%] | +0.206 |
| **axiom** | 0.569 [0.500, 0.636] | 267 | -0.023 [-0.061, +0.015] | +64.4% [+62.3%, +66.5%] | +0.018 |
| axiom lambda x0.3 | 0.588 [0.512, 0.662] | 590 | -0.003 [-0.040, +0.034] | +21.3% [+18.1%, +24.9%] | +0.038 |
| axiom lambda x3 | 0.558 [0.494, 0.625] | 191 | -0.034 [-0.085, +0.015] | +74.6% [+73.9%, +75.2%] | +0.008 |
| -calibration | 0.572 [0.503, 0.639] | 271 | -0.020 [-0.058, +0.018] | +63.8% [+61.4%, +66.0%] | +0.021 |
| -early-stop | 0.569 [0.500, 0.636] | 267 | -0.023 [-0.061, +0.015] | +64.4% [+62.3%, +66.5%] | +0.018 |
| -branching | 0.550 [0.485, 0.614] | 187 | -0.041 [-0.084, +0.002] | +75.0% [+75.0%, +75.0%] | +0.000 |

Matched budget (upper hull of each family): accuracy at AxiomServe's 267 tokens, and tokens needed to match rerank@4 (0.5915):

| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost | tokens to match the reference |
|---|---|---|---|
| classic (fixed@1, best@2..4) | 187 | 0.561 | 749.6 |
| token budget@B | 116 | 0.550 | never |
| AxiomServe (lambda dial) | 188 | 0.569 | 661.4 |
| threshold policy (no gain model) | 210 | 0.575 | never |
| features: v1 | 262 | 0.556 | never |
| features: v2 | 217 | 0.557 | never |
| features: free | 210 | 0.575 | never |
| features: seq | 208 | 0.561 | never |

(-early-stop is a no-op here: the deployed code policies never cut an answer short.)

### leetcode (227 test problems; reference = rerank@4)

| method | accuracy [95% CI] | tokens / problem | accuracy vs rerank@4 | tokens saved vs rerank@4 | accuracy vs fixed@1 |
|---|---|---|---|---|---|
| fixed@1 | 0.042 [0.023, 0.062] | 198 | -0.020 [-0.041, -0.001] | +75.0% [+75.0%, +75.0%] | +0.000 |
| rerank@2 | 0.051 [0.029, 0.075] | 396 | -0.011 [-0.025, +0.002] | +50.0% [+50.0%, +50.0%] | +0.009 |
| rerank@4 | 0.062 [0.031, 0.092] | 792 | +0.000 [+0.000, +0.000] | +0.0% [+0.0%, +0.0%] | +0.020 |
| budget@256 | 0.042 [0.023, 0.062] | 171 | -0.020 [-0.041, -0.001] | +78.5% [+77.8%, +79.1%] | +0.000 |
| budget@512 | 0.042 [0.023, 0.062] | 192 | -0.020 [-0.041, -0.001] | +75.7% [+75.4%, +76.0%] | +0.000 |
| oracle | 0.101 [0.062, 0.141] | 205 | +0.040 [+0.018, +0.066] | +74.1% [+72.5%, +75.6%] | +0.059 |
| **axiom** | 0.066 [0.035, 0.097] | 787 | +0.004 [-0.013, +0.026] | +0.7% [+0.1%, +1.4%] | +0.024 |
| axiom lambda x0.3 | 0.066 [0.035, 0.097] | 789 | +0.004 [-0.013, +0.026] | +0.4% [+0.0%, +0.9%] | +0.024 |
| axiom lambda x3 | 0.064 [0.033, 0.097] | 626 | +0.002 [-0.018, +0.022] | +21.0% [+17.7%, +24.2%] | +0.022 |
| -calibration | 0.066 [0.035, 0.097] | 788 | +0.004 [-0.013, +0.026] | +0.5% [+0.1%, +1.1%] | +0.024 |
| -early-stop | 0.066 [0.035, 0.097] | 787 | +0.004 [-0.013, +0.026] | +0.7% [+0.1%, +1.4%] | +0.024 |
| -branching | 0.042 [0.023, 0.062] | 198 | -0.020 [-0.041, -0.001] | +75.0% [+75.0%, +75.0%] | +0.000 |

Matched budget (upper hull of each family): accuracy at AxiomServe's 787 tokens, and tokens needed to match rerank@4 (0.0617):

| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost | tokens to match the reference |
|---|---|---|---|
| classic (fixed@1, best@2..4) | 198 | 0.062 | 792.4 |
| token budget@B | 118 | 0.042 | never |
| AxiomServe (lambda dial) | 267 | 0.066 | 580.9 |
| threshold policy (no gain model) | 666 | 0.066 | 686.3 |
| features: v1 | 715 | 0.062 | 715.2 |
| features: v2 | 678 | 0.062 | 722.9 |
| features: free | 702 | 0.062 | 753.3 |
| features: seq | 666 | 0.066 | 686.3 |

(-early-stop is a no-op here: the deployed code policies never cut an answer short.)

### math (500 test problems; reference = majority@4)

| method | accuracy [95% CI] | tokens / problem | accuracy vs majority@4 | tokens saved vs majority@4 | accuracy vs fixed@1 |
|---|---|---|---|---|---|
| fixed@1 | 0.507 [0.472, 0.544] | 592 | -0.068 [-0.083, -0.053] | +75.0% [+75.0%, +75.0%] | +0.000 |
| majority@2 | 0.507 [0.472, 0.544] | 1184 | -0.068 [-0.083, -0.053] | +50.0% [+50.0%, +50.0%] | +0.000 |
| majority@4 | 0.576 [0.533, 0.617] | 2368 | +0.000 [+0.000, +0.000] | +0.0% [+0.0%, +0.0%] | +0.068 |
| budget@256 | 0.258 [0.227, 0.290] | 257 | -0.318 [-0.356, -0.281] | +89.2% [+88.7%, +89.6%] | -0.250 |
| budget@512 | 0.435 [0.401, 0.471] | 424 | -0.140 [-0.165, -0.116] | +82.1% [+81.5%, +82.7%] | -0.072 |
| oracle | 0.758 [0.718, 0.794] | 402 | +0.182 [+0.152, +0.211] | +83.0% [+81.9%, +84.1%] | +0.251 |
| **axiom** | 0.598 [0.555, 0.637] | 1446 | +0.022 [+0.005, +0.040] | +38.9% [+36.4%, +41.3%] | +0.090 |
| axiom lambda x0.3 | 0.606 [0.562, 0.647] | 1692 | +0.030 [+0.011, +0.051] | +28.5% [+26.0%, +30.9%] | +0.099 |
| axiom lambda x3 | 0.569 [0.527, 0.610] | 967 | -0.006 [-0.028, +0.015] | +59.2% [+56.9%, +61.4%] | +0.061 |
| -calibration | 0.596 [0.554, 0.636] | 1428 | +0.021 [+0.003, +0.038] | +39.7% [+37.2%, +42.1%] | +0.088 |
| -early-stop | 0.605 [0.562, 0.647] | 1845 | +0.029 [+0.013, +0.047] | +22.1% [+20.0%, +24.3%] | +0.098 |
| -branching | 0.500 [0.465, 0.536] | 484 | -0.075 [-0.092, -0.060] | +79.6% [+78.9%, +80.2%] | -0.007 |

Matched budget (upper hull of each family): accuracy at AxiomServe's 1446 tokens, and tokens needed to match majority@4 (0.5755):

| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost | tokens to match the reference |
|---|---|---|---|
| classic (fixed@1, best@2..4) | 592 | 0.543 | 2367.5 |
| token budget@B | 136 | 0.505 | never |
| AxiomServe (lambda dial) | 419 | 0.598 | 1076.1 |
| threshold policy (no gain model) | 1058 | 0.573 | 1476.6 |
| features: v1 | 1031 | 0.572 | 1496.1 |
| features: v2 | 1022 | 0.570 | 1550.7 |
| features: free | 1058 | 0.573 | 1476.6 |
| features: seq | 1074 | 0.568 | 1528.5 |

### mbpp (497 test problems; reference = rerank@4)

| method | accuracy [95% CI] | tokens / problem | accuracy vs rerank@4 | tokens saved vs rerank@4 | accuracy vs fixed@1 |
|---|---|---|---|---|---|
| fixed@1 | 0.377 [0.344, 0.412] | 110 | -0.055 [-0.079, -0.033] | +75.0% [+75.0%, +75.0%] | +0.000 |
| rerank@2 | 0.413 [0.376, 0.453] | 221 | -0.019 [-0.035, -0.003] | +50.0% [+50.0%, +50.0%] | +0.036 |
| rerank@4 | 0.433 [0.390, 0.477] | 442 | +0.000 [+0.000, +0.000] | +0.0% [+0.0%, +0.0%] | +0.055 |
| budget@256 | 0.376 [0.343, 0.410] | 109 | -0.057 [-0.081, -0.035] | +75.4% [+75.2%, +75.7%] | -0.002 |
| budget@512 | 0.377 [0.344, 0.412] | 110 | -0.055 [-0.079, -0.033] | +75.0% [+75.0%, +75.1%] | +0.000 |
| oracle | 0.557 [0.513, 0.602] | 100 | +0.125 [+0.097, +0.155] | +77.3% [+76.7%, +78.0%] | +0.180 |
| **axiom** | 0.419 [0.379, 0.461] | 302 | -0.013 [-0.035, +0.008] | +31.6% [+29.9%, +33.4%] | +0.042 |
| axiom lambda x0.3 | 0.423 [0.381, 0.469] | 394 | -0.009 [-0.032, +0.014] | +10.9% [+9.6%, +12.4%] | +0.046 |
| axiom lambda x3 | 0.381 [0.345, 0.418] | 118 | -0.051 [-0.077, -0.026] | +73.3% [+72.7%, +73.8%] | +0.004 |
| -calibration | 0.419 [0.378, 0.460] | 313 | -0.014 [-0.036, +0.008] | +29.1% [+27.3%, +30.9%] | +0.042 |
| -early-stop | 0.419 [0.379, 0.461] | 302 | -0.013 [-0.035, +0.008] | +31.6% [+29.9%, +33.4%] | +0.042 |
| -branching | 0.377 [0.344, 0.412] | 110 | -0.055 [-0.079, -0.033] | +75.0% [+75.0%, +75.0%] | +0.000 |

Matched budget (upper hull of each family): accuracy at AxiomServe's 302 tokens, and tokens needed to match rerank@4 (0.4326):

| family | cheapest measured point (tokens) | accuracy at AxiomServe's cost | tokens to match the reference |
|---|---|---|---|
| classic (fixed@1, best@2..4) | 110 | 0.420 | 442.1 |
| token budget@B | 94 | 0.377 | never |
| AxiomServe (lambda dial) | 110 | 0.419 | never |
| threshold policy (no gain model) | 166 | 0.413 | never |
| features: v1 | 230 | 0.412 | never |
| features: v2 | 181 | 0.412 | never |
| features: free | 166 | 0.413 | never |
| features: seq | 168 | 0.416 | never |

(-early-stop is a no-op here: the deployed code policies never cut an answer short.)

majority@2 equals fixed@1 by construction: a 1-1 tie keeps the first answer.
