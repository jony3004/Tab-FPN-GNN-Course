"""Quick check that gradient-based prompt tuning works end to end.

Runs on one small dataset with few steps; compares the tuned prompts against
the kmeans_centroid warm start and the full context.

Usage: python scripts/smoke_prompt_tuning.py [--dataset diabetes] [--r 16]
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src.data import fixed_split, load_dataset  # noqa: E402
from src.prompt_tuning import tune_prompts  # noqa: E402
from src.selection import SELECTORS  # noqa: E402
from src.sweep import evaluate_context  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="diabetes")
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    X, y = load_dataset(args.dataset)
    X_tr, X_te, y_tr, y_te = fixed_split(X, y, args.seed)
    n_classes = len(np.unique(y))

    print("Baselines:")
    for sel in ["full", "kmeans_centroid", "random"]:
        X_c, y_c = SELECTORS[sel](X_tr, y_tr, args.r, seed=args.seed)
        auc, _, _ = evaluate_context(X_c, y_c, X_te, y_te, n_classes, 4,
                                     args.device, args.seed)
        print(f"  {sel:16s} r={len(y_c):4d} auc={auc:.4f}")

    print(f"\nTuning {args.r} prompts for {args.steps} steps...")
    X_p, y_p, losses = tune_prompts(X_tr, y_tr, args.r, seed=args.seed,
                                    steps=args.steps, device=args.device)
    auc, _, _ = evaluate_context(X_p, y_p, X_te, y_te, n_classes, 4,
                                 args.device, args.seed)
    print(f"\n  learned_prompts  r={len(y_p):4d} auc={auc:.4f} "
          f"(loss {losses[0]:.4f} -> {losses[-1]:.4f})")


if __name__ == "__main__":
    main()
