"""GNN-compressor sweep: same protocol as run_prompt_sweep.py.

Produces CSV rows with selector='gnn_prompts' (override with
--selector-name), schema-compatible with the other result CSVs. The flags
--tau, --no-warm-start, --layers and --residual select the ablation arms.

Usage:
    python scripts/run_gnn_sweep.py --device cuda --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import CC18_NUMERICAL_18  # noqa: E402
from src.gnn_compressor import tune_gnn_prompts  # noqa: E402
from src.sweep import run_sweep  # noqa: E402

STEP_SCALING_THRESHOLD = 128  # large-r runs are the underfit ones


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=list(CC18_NUMERICAL_18),
                   choices=list(CC18_NUMERICAL_18))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--r", nargs="+", type=int, default=[8, 16, 32, 64, 128, 256])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--k", type=int, default=10, help="kNN graph neighbors")
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--tau", type=float, default=0.1,
                   help="pooling softmax temperature (1.0 = soft ablation)")
    p.add_argument("--no-warm-start", action="store_true",
                   help="disable k-means-medoid query init (ablation)")
    p.add_argument("--residual", action="store_true",
                   help="add a free offset to each pooled summary, letting "
                        "it leave the convex hull of the real rows")
    p.add_argument("--no-step-scaling", action="store_true",
                   help=f"disable doubling of steps for r >= "
                        f"{STEP_SCALING_THRESHOLD}")
    p.add_argument("--n-estimators", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--selector-name", default="gnn_prompts")
    p.add_argument("--out", default="results/gnn_prompts.csv")
    args = p.parse_args()

    def compress(X, y, r, seed, teacher_p):
        steps = args.steps
        if r >= STEP_SCALING_THRESHOLD and not args.no_step_scaling:
            steps *= 2
        X_p, y_p, _ = tune_gnn_prompts(
            X, y, r, seed=seed, steps=steps, lr=args.lr, k=args.k,
            hidden=args.hidden, n_layers=args.layers, tau=args.tau,
            warm_start=not args.no_warm_start, residual=args.residual,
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
