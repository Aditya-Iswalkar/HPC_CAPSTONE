# Results summary (auto-generated from results/*.csv)

GPU: **Tesla T4**. Steady-state values are the mean of epochs 2 to N.

| Mode | Epoch time (s) | Throughput (img/s) | Speedup vs FP32 | Peak alloc (MB) | Final test acc (%) | Best test acc (%) | Best-acc diff vs FP32 (pp) | Mean GPU util (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU FP32 | 36.68 ± 0.25 | 1,363 | 1.00x | 747 | 74.21 | 79.20 | +0.00 | 98.5 |
| GPU AMP FP16 | 19.57 ± 0.51 | 2,557 | 1.87x | 443 | 78.71 | 78.71 | -0.49 | 79.65 |

Peak memory = max over epochs 2-N (epoch 1 of a fresh process also holds a one-off cuDNN autotuning workspace). Test accuracy swings by several points between epochs (fixed learning rate, no schedule), so the best-epoch value is the fairer comparison.
