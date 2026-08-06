"""Week-1 benchmark: frozen TabPFN + context-selection baselines.

Usage (from the repo root):
    python scripts/run_week1.py                          # full run, 3 seeds
    python scripts/run_week1.py --datasets wdbc diabetes --seeds 0 --r 32 64
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CC18_NUMERICAL_18  # noqa: E402
from src.evaluate import run_benchmark  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(CC18_NUMERICAL_18),
                   choices=list(CC18_NUMERICAL_18))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--selectors", nargs="+",
                   default=["random", "kmeans_centroid", "kmeans_medoid"])
    p.add_argument("--r", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--n-estimators", type=int, default=4,
                   help="TabPFN ensemble size (lower = faster on CPU)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/week1_baselines.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df = run_benchmark(
        datasets=args.datasets, seeds=args.seeds, selectors=args.selectors,
        r_values=args.r, n_estimators=args.n_estimators, device=args.device,
        out_csv=args.out,
    )
    print(f"\nWrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
