# Adapter grid summary (a100)

| run | place | bn | lr | best_step | l2_val | l2_test | ls_dev | ls_test | Δls_test |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| adapter_bn32_lr1e-4_all_a100 | all | 32 | 0.000100 | 800 | 10.25 | 11.72 | 4.10 | 3.95 | 0.58 |
| adapter_bn64_lr1e-4_a100 | encoder | 64 | 0.000100 | 1000 | 10.46 | 11.85 | 4.05 | 3.82 | 0.44 |
| adapter_bn128_lr1e-4_a100 | encoder | 128 | 0.000100 | 1200 | 10.34 | 11.96 | 4.13 | 4.08 | 0.71 |
| adapter_bn32_lr3e-4_a100 | encoder | 32 | 0.000300 | 600 | 10.69 | 11.96 | 4.02 | 3.75 | 0.37 |
| adapter_bn64_lr3e-4_a100 | encoder | 64 | 0.000300 | 1200 | 10.34 | 12.24 | 4.37 | 4.18 | 0.80 |
| adapter_bn32_lr1e-4_a100 | encoder | 32 | 0.000100 | 600 | 10.69 | 12.26 | 3.80 | 3.60 | 0.22 |
| adapter_bn64_lr1e-4_all_a100 | all | 64 | 0.000100 | 200 | 10.17 | 12.28 | 3.89 | 3.73 | 0.35 |
| adapter_bn128_lr3e-4_a100 | encoder | 128 | 0.000300 | 1000 | 10.26 | 12.54 | 4.57 | 5.29 | 1.91 |
| adapter_bn64_lr1e-4_dec_a100 | decoder | 64 | 0.000100 | 1000 | 11.02 | 12.54 | 4.00 | 4.42 | 1.04 |

## Baseline Whisper-small

- l2_val=11.46
- l2_test=13.70
- ls_dev=3.43
- ls_test=3.38

Δls_* = adapter − baseline (positive = forgetting).
