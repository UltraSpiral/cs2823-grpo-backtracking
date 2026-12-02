| Run | Start | Arm | Seed | Task | Success, start | Stop only | Letters only | Success, trained | Start, no STOP | Trained, no STOP | Gain | Stop part | Letter part | Stop share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| standard-start43s960-seed43-lr3e-6 | start A (seed 43) | Standard GRPO | 43 | fork | 0.771 | 0.771 | 0.957 | 0.959 | 0.771 | 0.959 | +0.188 | +0.001 | +0.187 | 0.01 |
| standard-start43s960-seed44-lr3e-6 | start A (seed 43) | Standard GRPO | 44 | fork | 0.771 | 0.771 | 0.975 | 0.975 | 0.771 | 0.975 | +0.203 | +0.000 | +0.203 | 0.00 |
| masked-start43s960-seed42-lr3e-6 | start A (seed 43) | Masked GRPO | 42 | fork | 0.771 | 0.771 | 0.781 | 0.779 | 0.771 | 0.779 | +0.008 | -0.001 | +0.009 | -0.12 |
| masked-start43s960-seed43-lr3e-6 | start A (seed 43) | Masked GRPO | 43 | fork | 0.771 | 0.771 | 0.730 | 0.730 | 0.771 | 0.730 | -0.041 | +0.000 | -0.041 | -0.00 |
| masked-start43s960-seed44-lr3e-6 | start A (seed 43) | Masked GRPO | 44 | fork | 0.771 | 0.771 | 0.758 | 0.758 | 0.771 | 0.758 | -0.014 | +0.000 | -0.014 | -0.00 |
| random-drop-start43s960-seed42-lr3e-6 | start A (seed 43) | Random drop | 42 | fork | 0.771 | 0.771 | 0.879 | 0.879 | 0.771 | 0.879 | +0.107 | +0.000 | +0.107 | 0.00 |
| random-drop-start43s960-seed43-lr3e-6 | start A (seed 43) | Random drop | 43 | fork | 0.771 | 0.771 | 0.910 | 0.910 | 0.771 | 0.910 | +0.139 | +0.000 | +0.139 | 0.00 |
| random-drop-start43s960-seed44-lr3e-6 | start A (seed 43) | Random drop | 44 | fork | 0.771 | 0.771 | 0.807 | 0.807 | 0.771 | 0.807 | +0.035 | +0.000 | +0.035 | 0.00 |
| standard-randomreward-start43s960-seed42-lr3e-6 | start A (seed 43) | Random reward | 42 | fork | 0.771 | 0.518 | 0.221 | 0.186 | 0.771 | 0.219 | -0.586 | -0.145 | -0.441 | 0.25 |
| standard-start45s960-seed42-lr3e-6 | start B (seed 45) | Standard GRPO | 42 | fork | 0.469 | 0.666 | 0.535 | 0.967 | 0.666 | 0.969 | +0.498 | +0.314 | +0.184 | 0.63 |
| standard-start45s960-seed43-lr3e-6 | start B (seed 45) | Standard GRPO | 43 | fork | 0.469 | 0.666 | 0.551 | 0.908 | 0.666 | 0.908 | +0.439 | +0.277 | +0.162 | 0.63 |
| standard-start45s960-seed44-lr3e-6 | start B (seed 45) | Standard GRPO | 44 | fork | 0.469 | 0.666 | 0.482 | 0.980 | 0.666 | 0.980 | +0.512 | +0.348 | +0.164 | 0.68 |
| masked-start45s960-seed42-lr3e-6 | start B (seed 45) | Masked GRPO | 42 | fork | 0.469 | 0.496 | 0.490 | 0.510 | 0.666 | 0.658 | +0.041 | +0.023 | +0.018 | 0.57 |
| masked-start45s960-seed43-lr3e-6 | start B (seed 45) | Masked GRPO | 43 | fork | 0.469 | 0.496 | 0.492 | 0.504 | 0.666 | 0.635 | +0.035 | +0.020 | +0.016 | 0.56 |
| masked-start45s960-seed44-lr3e-6 | start B (seed 45) | Masked GRPO | 44 | fork | 0.469 | 0.496 | 0.469 | 0.475 | 0.666 | 0.633 | +0.006 | +0.017 | -0.011 | 2.83 |
| random-drop-start45s960-seed42-lr3e-6 | start B (seed 45) | Random drop | 42 | fork | 0.469 | 0.666 | 0.576 | 0.764 | 0.666 | 0.764 | +0.295 | +0.192 | +0.103 | 0.65 |
| random-drop-start45s960-seed43-lr3e-6 | start B (seed 45) | Random drop | 43 | fork | 0.469 | 0.666 | 0.682 | 0.809 | 0.666 | 0.809 | +0.340 | +0.162 | +0.178 | 0.48 |
| random-drop-start45s960-seed44-lr3e-6 | start B (seed 45) | Random drop | 44 | fork | 0.469 | 0.666 | 0.504 | 0.701 | 0.666 | 0.701 | +0.232 | +0.197 | +0.035 | 0.85 |
| standard-d1-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 42 | depth 1 | 0.633 | 0.625 | 0.984 | 1.000 | 0.625 | 1.000 | +0.367 | +0.004 | +0.363 | 0.01 |
| standard-d1-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 42 | depth 2 | 0.289 | 0.273 | 0.355 | 0.371 | 0.309 | 0.391 | +0.082 | +0.000 | +0.082 | 0.00 |
| standard-d1-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 42 | depth 3 | 0.078 | 0.031 | 0.219 | 0.180 | 0.164 | 0.273 | +0.102 | -0.043 | +0.145 | -0.42 |
| standard-d1-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 1 | 0.633 | 0.625 | 0.980 | 0.996 | 0.625 | 0.996 | +0.363 | +0.004 | +0.359 | 0.01 |
| standard-d1-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 2 | 0.289 | 0.305 | 0.578 | 0.613 | 0.309 | 0.637 | +0.324 | +0.025 | +0.299 | 0.08 |
| standard-d1-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 3 | 0.078 | 0.070 | 0.195 | 0.234 | 0.164 | 0.328 | +0.156 | +0.016 | +0.141 | 0.10 |
| standard-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 1 | 0.633 | 0.625 | 0.977 | 0.980 | 0.625 | 0.980 | +0.348 | -0.002 | +0.350 | -0.01 |
| standard-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 2 | 0.289 | 0.309 | 0.621 | 0.730 | 0.309 | 0.730 | +0.441 | +0.064 | +0.377 | 0.15 |
| standard-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 43 | depth 3 | 0.078 | 0.156 | 0.203 | 0.375 | 0.164 | 0.367 | +0.297 | +0.125 | +0.172 | 0.42 |
| standard-d1-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 1 | 0.633 | 0.402 | 0.273 | 0.273 | 0.625 | 0.273 | -0.359 | -0.115 | -0.244 | 0.32 |
| standard-d1-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 2 | 0.289 | 0.086 | 0.086 | 0.031 | 0.309 | 0.094 | -0.258 | -0.129 | -0.129 | 0.50 |
| standard-d1-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 3 | 0.078 | 0.000 | 0.000 | 0.000 | 0.164 | 0.000 | -0.078 | -0.039 | -0.039 | 0.50 |
| standard-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 1 | 0.633 | 0.625 | 0.980 | 0.992 | 0.625 | 0.992 | +0.359 | +0.002 | +0.357 | 0.01 |
| standard-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 2 | 0.289 | 0.309 | 0.422 | 0.512 | 0.309 | 0.508 | +0.223 | +0.055 | +0.168 | 0.25 |
| standard-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Standard GRPO | 44 | depth 3 | 0.078 | 0.141 | 0.242 | 0.336 | 0.164 | 0.367 | +0.258 | +0.078 | +0.180 | 0.30 |
| masked-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 42 | depth 1 | 0.633 | 0.625 | 0.715 | 0.723 | 0.625 | 0.723 | +0.090 | +0.000 | +0.090 | 0.00 |
| masked-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 42 | depth 2 | 0.289 | 0.309 | 0.359 | 0.391 | 0.309 | 0.391 | +0.102 | +0.025 | +0.076 | 0.25 |
| masked-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 42 | depth 3 | 0.078 | 0.164 | 0.133 | 0.219 | 0.164 | 0.219 | +0.141 | +0.086 | +0.055 | 0.61 |
| masked-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 43 | depth 1 | 0.633 | 0.625 | 0.680 | 0.684 | 0.625 | 0.684 | +0.051 | -0.002 | +0.053 | -0.04 |
| masked-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 43 | depth 2 | 0.289 | 0.309 | 0.312 | 0.344 | 0.309 | 0.344 | +0.055 | +0.025 | +0.029 | 0.46 |
| masked-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 43 | depth 3 | 0.078 | 0.164 | 0.180 | 0.211 | 0.164 | 0.211 | +0.133 | +0.059 | +0.074 | 0.44 |
| masked-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 44 | depth 1 | 0.633 | 0.625 | 0.605 | 0.613 | 0.625 | 0.613 | -0.020 | +0.000 | -0.020 | -0.00 |
| masked-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 44 | depth 2 | 0.289 | 0.309 | 0.320 | 0.332 | 0.309 | 0.332 | +0.043 | +0.016 | +0.027 | 0.36 |
| masked-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Masked GRPO | 44 | depth 3 | 0.078 | 0.164 | 0.094 | 0.133 | 0.164 | 0.133 | +0.055 | +0.062 | -0.008 | 1.14 |
| random-drop-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random drop | 42 | depth 1 | 0.633 | 0.625 | 0.441 | 0.441 | 0.625 | 0.441 | -0.191 | -0.004 | -0.188 | 0.02 |
| random-drop-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random drop | 42 | depth 2 | 0.289 | 0.309 | 0.340 | 0.352 | 0.309 | 0.352 | +0.062 | +0.016 | +0.047 | 0.25 |
| random-drop-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random drop | 42 | depth 3 | 0.078 | 0.164 | 0.156 | 0.156 | 0.164 | 0.156 | +0.078 | +0.043 | +0.035 | 0.55 |
| random-drop-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Random drop | 43 | depth 1 | 0.633 | 0.625 | 0.523 | 0.527 | 0.625 | 0.527 | -0.105 | -0.002 | -0.104 | 0.02 |
| random-drop-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Random drop | 43 | depth 2 | 0.289 | 0.309 | 0.230 | 0.246 | 0.309 | 0.246 | -0.043 | +0.018 | -0.061 | -0.41 |
| random-drop-d12-start43-seed43-lr3e-6 | tree start seed 43, step 960 | Random drop | 43 | depth 3 | 0.078 | 0.164 | 0.180 | 0.219 | 0.164 | 0.219 | +0.141 | +0.062 | +0.078 | 0.44 |
| random-drop-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Random drop | 44 | depth 1 | 0.633 | 0.625 | 0.574 | 0.586 | 0.625 | 0.586 | -0.047 | +0.002 | -0.049 | -0.04 |
| random-drop-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Random drop | 44 | depth 2 | 0.289 | 0.309 | 0.312 | 0.316 | 0.309 | 0.332 | +0.027 | +0.012 | +0.016 | 0.43 |
| random-drop-d12-start43-seed44-lr3e-6 | tree start seed 43, step 960 | Random drop | 44 | depth 3 | 0.078 | 0.156 | 0.148 | 0.172 | 0.164 | 0.172 | +0.094 | +0.051 | +0.043 | 0.54 |
| standard-randomreward-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random reward | 42 | depth 1 | 0.633 | 0.000 | 0.008 | 0.000 | 0.625 | 0.008 | -0.633 | -0.320 | -0.312 | 0.51 |
| standard-randomreward-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random reward | 42 | depth 2 | 0.289 | 0.000 | 0.000 | 0.000 | 0.309 | 0.000 | -0.289 | -0.145 | -0.145 | 0.50 |
| standard-randomreward-d12-start43-seed42-lr3e-6 | tree start seed 43, step 960 | Random reward | 42 | depth 3 | 0.078 | 0.000 | 0.000 | 0.000 | 0.164 | 0.000 | -0.078 | -0.039 | -0.039 | 0.50 |

One row per stop-split result (backtracking.stopsplit) and task. Stop only: P(STOP) from the trained checkpoint, letters from the start; letters only: the reverse. Gain = trained minus start; the stop part is the Shapley average of the two ways of swapping P(STOP), the letter part is the rest; stop share = stop part / gain (-- when the gain is zero). No STOP: STOP forbidden.
