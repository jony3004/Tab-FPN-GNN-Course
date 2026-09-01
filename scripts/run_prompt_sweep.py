"""Learned-prompts sweep: tune r pseudo-rows per (dataset, seed, r), evaluate.

Produces CSV rows with selector='learned_prompts', schema-compatible with the
other result CSVs. The full-context teacher is computed once per
(dataset, seed) and reused across all r values; tuning time lands in
t_select_s.

Usage:
    python scripts/run_prompt_sweep.py --device cuda --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CC18_NUMERICAL_18  # noqa: E402
from src.prompt_tuning import tune_prompts  # noqa: E402
from src.sweep import run_sweep  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(CC18_NUMERICAL_18),
                   choices=list(CC18_NUMERICAL_18))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--r", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--n-estimators", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--selector-name", default="learned_prompts")
    p.add_argument("--out", default="results/learned_prompts.csv")
    args = p.parse_args()

    def compress(X, y, r, seed, teacher_p):
        X_p, y_p, _ = tune_prompts(
            X, y, r, seed=seed, steps=args.steps, lr=args.lr,
            device=args.device, verbose=False, teacher_p=teacher_p,
        )
        return X_p, y_p

    run_sweep(
        compressors={args.selector_name: compress}, datasets=args.datasets,
        seeds=args.seeds, r_values=args.r, out_csv=args.out,
        n_estimators=args.n_estimators, device=args.device, needs_teacher=True,
    )


if __name__ == "__main__":
    main()
