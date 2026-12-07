#!/usr/bin/env python3
"""Build the two simulator inputs from the raw Alibaba cluster-trace-v2018 files.

Reads (headerless CSVs, as distributed by Alibaba):
    data/alibaba_traces/batch_task.csv      first `data.sample_size` rows (250,000)
    data/alibaba_traces/machine_meta.csv    all rows

Writes:
    data/processed/trace_workload.npy       (245,774, 3)  cpu cores, memory MB, duration s
    data/processed/machine_topology.npy     (4,034, 2)    cpu cores, memory MB per machine

The arrays are built with the same loader methods that produced the published
results (src/data_loader.py) and are checked against the SHA-256 fingerprints
of the arrays used in the study.

    python scripts/prepare_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

# SHA-256 of the array contents (float64, C order) used for every reported result
EXPECTED = {
    "trace_workload.npy": ((245774, 3),
                           "4f850665c44f507c4159a4a92586e17de62786956dce248bc6b1003db7b4a860"),
    "machine_topology.npy": ((4034, 2),
                             "26710f194981333509379c635d37ed845c6a5915fa82f3f17fe3aaf63c77761d"),
}


def _load_data_loader():
    # Import src/data_loader.py directly, so this step needs only numpy, pandas
    # and pyyaml (importing the `src` package would also import torch).
    spec = importlib.util.spec_from_file_location("data_loader", ROOT / "src" / "data_loader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fingerprint(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "sweep" / "config_250k_sweep_c.yaml"))
    ap.add_argument("--trace-dir", default=None, help="default: data.trace_path from the config")
    ap.add_argument("--out-dir", default=None, help="default: data.processed_path from the config")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))["data"]
    trace_dir = ROOT / (args.trace_dir or cfg["trace_path"])
    out_dir = ROOT / (args.out_dir or cfg["processed_path"])
    sample_size = int(cfg["sample_size"])

    for name in ("batch_task.csv", "machine_meta.csv"):
        if not (trace_dir / name).exists():
            print(f"[FAIL] {trace_dir / name} not found. Run scripts/download_alibaba_v2018 first.")
            return 1

    dl = _load_data_loader()
    loader = dl.AlibabaTraceLoader(str(trace_dir) + "/")
    loader.load_traces(task_file="batch_task", machine_file="machine_meta",
                       sample_size=sample_size)
    workload = loader.prepare_trace_workload()
    topology = loader.prepare_machine_topology()

    out_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, arr in (("trace_workload.npy", workload), ("machine_topology.npy", topology)):
        np.save(out_dir / name, arr)
        shape, digest = EXPECTED[name]
        match = tuple(arr.shape) == shape and fingerprint(arr) == digest
        ok &= match
        print(f"[{'MATCH' if match else 'MISMATCH'}] {out_dir / name}  shape={arr.shape}")
    if not ok:
        print("[FAIL] The arrays differ from those used in the study. Check that the "
              "trace files are the unmodified Alibaba v2018 originals.")
        return 1
    print("[OK] Simulator inputs are identical to those used for the reported results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
