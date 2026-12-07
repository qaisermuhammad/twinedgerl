# Data

Nothing in this folder is tracked by git except this file and the `.gitkeep` placeholders.

```
data/
├── alibaba_traces/          raw Alibaba cluster-trace-v2018 tables (headerless CSV)
│   ├── batch_task.csv       from batch_task.tar.gz   (~125 MB compressed)
│   └── machine_meta.csv     from machine_meta.tar.gz (~92 KB compressed)
└── processed/               simulator inputs built by scripts/prepare_data.py
    ├── trace_workload.npy   (245774, 3) float64: CPU cores, memory MB, duration s
    └── machine_topology.npy (4034, 2)   float64: CPU cores, memory MB
```

1. Download and verify: `scripts/download_alibaba_v2018.ps1` (Windows) or `scripts/download_alibaba_v2018.sh` (Linux/macOS).
2. Build the arrays: `python scripts/prepare_data.py` (prints `MATCH` when they equal the arrays used in the paper).

How the arrays are built (`src/data_loader.py`):

- **Tasks:** the first 250,000 rows of `batch_task.csv` (`data.sample_size` in the config) are read. Only `status == Terminated` rows with valid fields are kept: 245,774 tasks.
  - CPU = `plan_cpu / 100` cores (minimum 0.1).
  - Memory = `plan_mem × 16384` MB (minimum 256).
  - Duration = `end_time − start_time` seconds (minimum 1).
- **Machines:** one row per `machine_id` from `machine_meta.csv`: 4,034 machines.
  - CPU = `cpu_num`.
  - Memory = `mem_size × 655.36` MB.

The other four tables of the trace (machine_usage, container_meta, container_usage, batch_instance; about 48 GB in total) are not needed.

Source: <https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md>
