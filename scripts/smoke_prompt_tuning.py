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

from src.data import fixed_split, load_dataset  # noqa: E402
from src.evaluate import evaluate_once  # noqa: E402
from src.prompt_tuning import tune_prompts  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.model_loading import ModelVersion  # noqa: E402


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

    print("Baselines:")
    for sel in ["full", "kmeans_centroid", "random"]:
        res = evaluate_once(X_tr, y_tr, X_te, y_te, sel,
                            None if sel == "full" else args.r, args.seed,
                            device=args.device)
        print(f"  {sel:16s} r={res['r_actual']:4d} auc={res['roc_auc_ovo']:.4f}")

    print(f"\nTuning {args.r} prompts for {args.steps} steps...")
    X_p, y_p, losses = tune_prompts(X_tr, y_tr, args.r, seed=args.seed,
                                    steps=args.steps, device=args.device)

    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=4, device=args.device,
        random_state=args.seed)
    clf.fit(X_p, y_p)
    proba = clf.predict_proba(X_te)
    if len(np.unique(y_tr)) == 2:
        auc = roc_auc_score(y_te, proba[:, 1])
    else:
        auc = roc_auc_score(y_te, proba, multi_class="ovo", labels=clf.classes_)
    print(f"\n  learned_prompts  r={len(y_p):4d} auc={auc:.4f} "
          f"(loss {losses[0]:.4f} -> {losses[-1]:.4f})")


if __name__ == "__main__":
    main()
