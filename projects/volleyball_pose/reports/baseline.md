# Benchmark comparison

| | cpu-fp32 | cuda-fp32 | cuda-fp16 |
|---|---:|---:|---:|
| mode | saturated, queue 8 block | saturated, queue 8 block | saturated, queue 8 block |
| throughput (records/s) | 0.89 | 6.96 | 6.18 |
| frames skipped (late) | 0 | 0 | 0 |
| dropped in queues | 0 | 0 | 0 |
| end-to-end latency p50 (ms) | 11270.40 | 1425.09 | 1584.68 |
| end-to-end latency p95 (ms) | 12711.09 | 1713.26 | 1944.07 |
| predict stage p50 (ms) | 1125.08 | 140.81 | 158.12 |
| predict stage p95 (ms) | 1430.45 | 192.29 | 207.53 |
| source stage p50 (ms) | 5.23 | 9.87 | 9.67 |
| source stage p95 (ms) | 7.13 | 12.42 | 12.15 |
| guard stage p50 (ms) | 1.45 | 3.01 | 2.85 |
| guard stage p95 (ms) | 2.23 | 4.07 | 4.17 |
| peak RSS (MiB) | 587 | 1559 | 1872 |
| GPU memory peak (MiB) | 70 | 592 | 406 |

| run | config | models | device(s) | power | commit |
|---|---|---|---|---|---|
| cpu-fp32 | `projects/volleyball_pose/configs/bench_pose_cpu.yaml` | top_down[yolox-640x640+rtmpose-192x256] | Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; NVIDIA GeForce RTX 4050 Laptop GPU | ac | bea0995533 (dirty) |
| cuda-fp32 | `projects/volleyball_pose/configs/bench_pose_cuda.yaml` | top_down[yolox-640x640+rtmpose-192x256] | Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; NVIDIA GeForce RTX 4050 Laptop GPU | ac | bea0995533 (dirty) |
| cuda-fp16 | `projects/volleyball_pose/configs/bench_pose_cuda_fp16.yaml` | top_down[yolox-640x640-fp16+rtmpose-192x256-fp16] | Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; NVIDIA GeForce RTX 4050 Laptop GPU | ac | bea0995533 (dirty) |
