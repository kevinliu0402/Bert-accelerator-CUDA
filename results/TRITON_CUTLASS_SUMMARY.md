# Triton and CUTLASS results

```
Tesla T4, 7.5, 580.82.07, 1590 MHz
Build cuda_13.0.r13.0/compiler.36424714_0
torch 2.14.1+cu130 cuda 13.0 | triton 3.8.0
cutlass 5c179edeb3e2abd0dd1da18bd1aa88ee98e4f8ee 2026-11-25
```

Run log: hand-written CUDA baseline OK; CUTLASS 0 correctness failure(s); Triton correctness 0 failure(s); exit status 0.
Saved from the notebook output of the 2026-11-27 Colab run; the raw CSVs were lost when the runtime was recycled
(rerun `bash scripts/run_triton_cutlass.sh data` to regenerate them).

## GEMM throughput (GFLOP/s, % of cuBLAS at the same precision; Triton/cuBLAS timed as CUDA-graph replays)

| layer | sentences | M | cuBLAS FP32 | Triton FP32 | hand reg64 FP32 | CUTLASS FP32 SIMT | cuBLAS FP16 | Triton FP16 | CUTLASS FP16 TC (best tile) |
|---|---|---|---|---|---|---|---|---|---|
| QKV | 1 | 32 | 555 (100%) | 325 (58%) | – | 202 (58%) | 842 (100%) | 460 (55%) | 500 (115%) c_64x64 |
| QKV | 10 | 320 | 2855 (100%) | 2666 (93%) | – | 1776 (92%) | 5801 (100%) | 2592 (45%) | 4336 (115%) c_64x64 |
| QKV | 64 | 2048 | 3166 (100%) | 3052 (96%) | – | 4041 (82%) | 12358 (100%) | 2784 (22%) | 13525 (128%) c_64x64 |
| QKV | 256 | 8192 | 3883 (100%) | 3234 (83%) | – | 3084 (49%) | 15185 (100%) | 2644 (17%) | 13072 (95%) 128x128 |
| FFN1 | 1 | 32 | 738 (100%) | 607 (82%) | 145 (51%) | 374 (82%) | 1114 (100%) | 604 (54%) | 707 (156%) c_64x64 |
| FFN1 | 10 | 320 | 3814 (100%) | 3410 (89%) | 1329 (80%) | 3419 (93%) | 7878 (100%) | 3080 (39%) | 6652 (145%) c_64x64 |
| FFN1 | 64 | 2048 | 3219 (100%) | 3017 (94%) | 2338 (90%) | 3366 (64%) | 14694 (100%) | 2709 (18%) | 16374 (122%) 128x128 |
| FFN1 | 256 | 8192 | 3639 (100%) | 3116 (86%) | 2356 (85%) | 3087 (50%) | 16387 (100%) | 2586 (16%) | 13286 (91%) 128x128 |
| FFN2 | 1 | 32 | 612 (100%) | 191 (31%) | 56 (20%) | 127 (33%) | 973 (100%) | 197 (20%) | 468 (79%) c_64x64 |
| FFN2 | 10 | 320 | 3176 (100%) | 1794 (56%) | 639 (25%) | 1269 (42%) | 6837 (100%) | 1887 (28%) | 4511 (75%) c_64x64 |
| FFN2 | 64 | 2048 | 3240 (100%) | 2652 (82%) | 1909 (56%) | 3520 (82%) | 14828 (100%) | 2715 (18%) | 15763 (133%) c_64x64 |
| FFN2 | 256 | 8192 | 2393 (100%) | 2398 (100%) | 2135 (68%) | 2835 (61%) | 15517 (100%) | 2318 (15%) | 15034 (105%) 128x128 |

Triton and CUTLASS numbers include the fused bias; cuBLAS and reg64 rows are GEMM only. % columns compare with cuBLAS from the same run (Triton vs torch.matmul, CUTLASS vs cublasSgemm/GemmEx).

## Fused epilogue: bias + GELU inside the GEMM vs cuBLAS addmm followed by GELU (µs)

| dtype | sentences | addmm + gelu (graph) | Triton fused (graph) | speedup | addmm + gelu (eager launch) | Triton fused (eager launch) |
|---|---|---|---|---|---|---|
| float32 | 1 | 7.26 | 7.289 | 1.00x | 26.077 | 65.427 |
| float16 | 1 | 4.577 | 7.297 | 0.63x | 24.978 | 61.941 |
| float32 | 10 | 18.603 | 17.338 | 1.07x | 25.61 | 67.886 |
| float16 | 10 | 8.683 | 15.547 | 0.56x | 26.808 | 67.896 |
| float32 | 64 | 124.201 | 99.452 | 1.25x | 129.287 | 100.747 |
| float16 | 64 | 33.997 | 105.564 | 0.32x | 34.857 | 106.691 |
| float32 | 256 | 487.852 | 372.2 | 1.31x | 500.245 | 373.577 |
| float16 | 256 | 143.824 | 436.05 | 0.33x | 146.145 | 432.974 |

## Launch overhead: eager-launch vs CUDA-graph time for the GEMM alone (µs)

| layer | sentences | dtype | impl | eager launch | graph replay |
|---|---|---|---|---|---|
| QKV | 1 | float32 | cublas | 18.534 | 5.669 |
| QKV | 1 | float32 | triton | 62.935 | 9.69 |
| QKV | 1 | float16 | cublas | 14.657 | 3.735 |
| QKV | 1 | float16 | triton | 61.591 | 6.844 |
| QKV | 10 | float32 | cublas | 13.749 | 11.018 |
| QKV | 10 | float32 | triton | 62.804 | 11.801 |
| QKV | 10 | float16 | cublas | 14.275 | 5.422 |
| QKV | 10 | float16 | triton | 66.458 | 12.135 |
| QKV | 64 | float32 | cublas | 42.884 | 63.58 |
| QKV | 64 | float32 | triton | 63.8 | 65.966 |
| QKV | 64 | float16 | cublas | 21.589 | 16.292 |
| QKV | 64 | float16 | triton | 66.106 | 72.317 |
| QKV | 256 | float32 | cublas | 187.172 | 207.392 |
| QKV | 256 | float32 | triton | 204.111 | 249.024 |
| QKV | 256 | float16 | cublas | 56.417 | 53.032 |
| QKV | 256 | float16 | triton | 293.397 | 304.627 |
| FFN1 | 1 | float32 | cublas | 13.833 | 5.684 |
| FFN1 | 1 | float32 | triton | 63.085 | 6.912 |
| FFN1 | 1 | float16 | cublas | 15.933 | 3.767 |
| FFN1 | 1 | float16 | triton | 67.713 | 6.941 |
| FFN1 | 10 | float32 | cublas | 14.241 | 10.998 |
| FFN1 | 10 | float32 | triton | 62.423 | 12.298 |
| FFN1 | 10 | float16 | cublas | 14.019 | 5.324 |
| FFN1 | 10 | float16 | triton | 61.661 | 13.618 |
| FFN1 | 64 | float32 | cublas | 64.096 | 83.387 |
| FFN1 | 64 | float32 | triton | 65.576 | 88.966 |
| FFN1 | 64 | float16 | cublas | 24.627 | 18.268 |
| FFN1 | 64 | float16 | triton | 88.345 | 99.1 |
| FFN1 | 256 | float32 | cublas | 287.192 | 295.079 |
| FFN1 | 256 | float32 | triton | 301.027 | 344.637 |
| FFN1 | 256 | float16 | cublas | 72.796 | 65.526 |
| FFN1 | 256 | float16 | triton | 411.824 | 415.192 |
| FFN2 | 1 | float32 | cublas | 18.166 | 6.857 |
| FFN2 | 1 | float32 | triton | 62.639 | 21.917 |
| FFN2 | 1 | float16 | cublas | 15.032 | 4.311 |
| FFN2 | 1 | float16 | triton | 60.593 | 21.314 |
| FFN2 | 10 | float32 | cublas | 19.056 | 13.204 |
| FFN2 | 10 | float32 | triton | 62.567 | 23.386 |
| FFN2 | 10 | float16 | cublas | 16.06 | 6.135 |
| FFN2 | 10 | float16 | triton | 72.035 | 22.231 |
| FFN2 | 64 | float32 | cublas | 65.906 | 82.864 |
| FFN2 | 64 | float32 | triton | 69.847 | 101.213 |
| FFN2 | 64 | float16 | cublas | 23.763 | 18.103 |
| FFN2 | 64 | float16 | triton | 114.723 | 98.868 |
| FFN2 | 256 | float32 | cublas | 369.7 | 448.693 |
| FFN2 | 256 | float32 | triton | 399.414 | 447.733 |
| FFN2 | 256 | float16 | cublas | 81.091 | 69.198 |
| FFN2 | 256 | float16 | triton | 449.027 | 463.278 |

## Attention (µs eager launch / µs CUDA graph, and max abs error vs eager)

| dtype | sentences | eager | SDPA | Triton |
|---|---|---|---|---|
| float32 | 1 | 240.713 / 22.538 (0.0e+00) | 69.185 / 20.98 (1.8e-07) | 34.376 / 10.147 (1.8e-07) |
| float32 | 10 | 275.548 / 37.81 (0.0e+00) | 72.481 / 21.216 (1.2e-07) | 32.522 / 10.205 (1.2e-07) |
| float32 | 64 | 279.747 / 89.027 (0.0e+00) | 71.948 / 62.516 (1.8e-07) | 55.368 / 52.838 (1.5e-07) |
| float32 | 256 | 416.382 / 430.949 (0.0e+00) | 229.317 / 230.19 (2.4e-07) | 222.792 / 219.163 (1.8e-07) |
| float16 | 1 | 283.598 / 29.318 (0.0e+00) | 70.694 / 15.032 (3.1e-04) | 32.74 / 10.127 (3.1e-04) |
| float16 | 10 | 319.519 / 44.74 (0.0e+00) | 70.392 / 17.787 (4.9e-04) | 34.039 / 10.016 (4.9e-04) |
| float16 | 64 | 307.722 / 74.305 (0.0e+00) | 73.011 / 26.087 (4.9e-04) | 52.049 / 51.491 (4.9e-04) |
| float16 | 256 | 386.6 / 314.327 (0.0e+00) | 117.443 / 79.371 (4.9e-04) | 206.991 / 202.905 (4.9e-04) |

## Whole model latency (µs per batch)

| dtype | sentences | eager | torch.compile | eager+cudagraph | triton | triton+cudagraph |
|---|---|---|---|---|---|---|
| float32 | 1 | 740.45 | 587.35 | 85.92 | 755.75 | 96.15 |
| float32 | 10 | 1381.47 | 827.71 | 326.54 | 2437.65 | 103.42 |
| float32 | 64 | 773.86 | 416.13 | 540.87 | 850.93 | 355.39 |
| float32 | 256 | 2130.42 | 1763.8 | 2134.44 | 1394.52 | 1384.3 |
| float16 | 1 | 817.38 | 364.79 | 81.53 | 765.51 | 66.1 |
| float16 | 10 | 840.74 | 467.65 | 109.24 | 848.6 | 82.43 |
| float16 | 64 | 1109.54 | 570.13 | 247.98 | 1183.33 | 381.7 |
| float16 | 256 | 969.32 | 696.36 | 961.39 | 1524.68 | 1518.61 |

## Tensor-core check (Triton cache on the same runtime)

`grep mma.sync ~/.triton/cache/*/*.ptx`: 198 PTX files, 0 contain `mma.sync`. FP16 `_gemm_bias_act_kernel` variants contain only `fma.rn.f32` (512–2112 per kernel), i.e. Triton 3.8 lowers FP16 `tl.dot` to FP32 FMA on sm_75.
