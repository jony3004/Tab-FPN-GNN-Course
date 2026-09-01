"""Selection-baseline sweep: frozen TabPFN over datasets x seeds x r.

Usage (from the repo root):
    python scripts/run_baselines.py
    python scripts/run_baselines.py --datasets wdbc diabetes --seeds 0 --r 32 64
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CC18_NUMERICAL_18  # noqa: E402
from src.selection import SELECTORS  # noqa: E402
from src.sweep import run_sweep  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(CC18_NUMERICAL_18),
                   choices=list(CC18_NUMERICAL_18))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--selectors", nargs="+",
                   default=["random", "kmeans_centroid", "kmeans_medoid"])
    p.add_argument("--r", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--n-estimators", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/baselines.csv")
    args = p.parse_args()

    compressors = {
        sel: (lambda s: lambda X, y, r, seed, _t: SELECTORS[s](X, y, r, seed=seed))(sel)
        for sel in args.selectors
    }
    run_sweep(
        compressors=compressors, datasets=args.datasets, seeds=args.seeds,
        r_values=args.r, out_csv=args.out, n_estimators=args.n_estimators,
        device=args.device, include_full=True,
    )


if __name__ == "__main__":
    main()
