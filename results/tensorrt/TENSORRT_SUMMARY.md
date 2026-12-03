# TensorRT engines for the BERT block

```
Tesla T4, 7.5, 580.82.07, 1590 MHz
torch 2.14.1+cu130 cuda 13.0 | triton 3.8.0 | tensorrt 10.16.1.11
modelopt 0.48.0
```

## Accuracy on the 10 course sentences (FP64 reference)

| impl | correct /10 | agrees with FP64 /10 | max abs logit error |
|---|---|---|---|
| eager_fp32 | 10 | 10 | 8.851e-07 |
| eager_fp16 | 10 | 10 | 2.601e-03 |
| torch_compile_fp32 | 10 | 10 | 1.347e-06 |
| triton_fp32 | 10 | 10 | 2.505e-06 |
| trt_fp16 | 10 | 10 | 4.240e-03 |
| trt_fp32 | 10 | 10 | 1.326e-06 |
| trt_int8_calib | 10 | 10 | 4.240e-03 |
| trt_int8_modelopt | 9 | 9 | 8.372e-02 |

## Engine layers after TensorRT fusion (batch 64 profile)

| engine | layers |
|---|---|
| fp32 | 17 |
| fp16 | 23 |
| int8_calib | 23 |
| int8_modelopt | 24 |

## Latency per forward pass, µs (eager launch)

| impl | B=1 | B=10 | B=64 | B=256 |
|---|---|---|---|---|
| eager_fp32 | 810.9 | 857.7 | 825.1 | 1919.6 |
| eager_fp16 | 879.0 | 932.7 | 1127.9 | 903.8 |
| torch_compile_fp32 | 459.5 | 447.9 | 477.4 | 1540.2 |
| triton_fp32 | 858.5 | 931.7 | 921.1 | 1329.9 |
| trt_fp16 | 97.7 | 98.2 | 120.0 | 414.5 |
| trt_fp32 | 137.7 | 146.4 | 348.7 | 1411.5 |
| trt_int8_calib | 97.2 | 100.6 | 120.9 | 419.6 |
| trt_int8_modelopt | 94.9 | 97.2 | 96.5 | 293.9 |

## Latency per forward pass, µs (CUDA graph replay)

| impl | B=1 | B=10 | B=64 | B=256 |
|---|---|---|---|---|
| eager_fp32 | 161.8 | 157.8 | 499.4 | 1920.7 |
| eager_fp16 | 83.0 | 109.1 | 247.7 | 890.7 |
| torch_compile_fp32 | 124.8 | 91.4 | 337.7 | 1537.3 |
| triton_fp32 | 95.3 | 84.0 | 340.1 | 1322.9 |
| trt_fp16 | 61.1 | 65.0 | 119.9 | 406.3 |
| trt_fp32 | 132.3 | 141.0 | 356.9 | 1409.0 |
| trt_int8_calib | 61.2 | 64.7 | 120.8 | 416.5 |
| trt_int8_modelopt | 63.6 | 65.4 | 88.8 | 292.2 |
