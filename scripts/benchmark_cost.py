"""Cost benchmark: TabPFN inference latency and peak GPU memory vs context size.

Produces the quality-vs-cost panel the project statement asks for: for a grid
of context sizes m, measure wall-clock fit+predict time and (on CUDA) peak
GPU memory of a single frozen-TabPFN inference pass over a fixed query set.

Uses synthetic Gaussian data (cost depends on shapes, not values), d=32
features, 2 classes, 1000 query rows, repeated `--reps` times after a warmup.

Usage:
    python scripts/benchmark_cost.py --device cuda --out results/cost.csv
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.model_loading import ModelVersion  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m", nargs="+", type=int,
                   default=[8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--n-query", type=int, default=1000)
    p.add_argument("--n-estimators", type=int, default=4)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/cost.csv")
    args = p.parse_args()

    rng = np.random.default_rng(0)
    X_query = rng.normal(size=(args.n_query, args.d))
    cuda = args.device.startswith("cuda")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for m in args.m:
        X_ctx = rng.normal(size=(m, args.d))
        y_ctx = rng.integers(0, 2, size=m)
        y_ctx[:2] = [0, 1]  # ensure both classes present

        clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2, n_estimators=args.n_estimators,
            device=args.device, random_state=0,
            ignore_pretraining_limits=(m > 1024),
        )
        # warmup (includes model load / cudnn autotune)
        clf.fit(X_ctx, y_ctx)
        clf.predict_proba(X_query[:8])

        times = []
        for _ in range(args.reps):
            if cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            clf.fit(X_ctx, y_ctx)
            clf.predict_proba(X_query)
            if cuda:
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        peak_mb = (torch.cuda.max_memory_allocated() / 2**20) if cuda else float("nan")

        rows.append({
            "m_context": m, "d": args.d, "n_query": args.n_query,
            "n_estimators": args.n_estimators, "device": args.device,
            "time_mean_s": float(np.mean(times)),
            "time_std_s": float(np.std(times)),
            "peak_gpu_mem_mb": peak_mb,
        })
        print(f"m={m:5d}  time={np.mean(times):.3f}±{np.std(times):.3f}s  "
              f"peak_mem={peak_mb:.0f}MB", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)

    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
