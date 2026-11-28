# results/

| File | Content |
|---|---|
| `epoch_metrics.csv` | one row per epoch per run (all raw values) |
| `run_summary.csv` | one row per run |
| `comparison_main.csv` | GPU FP32 vs AMP FP16 (main experiment) |
| `comparison_workers0.csv` | same, with 0 DataLoader workers |
| `throughput_sweep.csv` | compute-only throughput, batch 64-512, every repeat kept |
| `results_summary.md` | auto-generated summary table |
| `environment.json`, `nvidia_smi.txt` | hardware / software inventory |
| `training_logs/` | full log of every run |
| `gpu_monitor/` | nvidia-smi samples (1 s) for every run |

Run tags: `main` = 10-epoch FP32 / AMP FP16 runs (2 trials each); `workers0` = 3-epoch runs with 0 DataLoader workers; `bf16_t4` = BF16 run on the T4 (emulated, so kept out of the main comparison).

The BF16 run was tagged `main` by the first version of the code and re-tagged `bf16_t4` afterwards; its run_id is unchanged so it still matches its log and gpu_monitor file. `peak_mem_allocated_mb` in `run_summary.csv` is the steady-state peak (epochs 2-10); `first_epoch_peak_alloc_mb` holds epoch 1.
