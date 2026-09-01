"""GNN-compressor sweep: same protocol as run_prompt_sweep.py.

Produces CSV rows with selector='gnn_prompts' (override with
--selector-name), schema-compatible with the other result CSVs.

Usage:
    python scripts/run_gnn_sweep.py --device cuda --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from tabpfn import TabPFNClassifier  # noqa: E402
from tabpfn.model_loading import ModelVersion  # noqa: E402

from src.data import CC18_NUMERICAL_18, fixed_split, load_dataset  # noqa: E402
from src.gnn_compressor import tune_gnn_prompts  # noqa: E402
from src.prompt_tuning import teacher_probs  # noqa: E402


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
                   help="pooling softmax temperature (1.0 = original soft "
                        "version, for the ablation)")
    p.add_argument("--no-warm-start", action="store_true",
                   help="disable k-means-medoid query init (ablation)")
    p.add_argument("--residual", action="store_true",
                   help="add a free offset to each pooled summary, letting "
                        "it leave the convex hull of the real rows")
    p.add_argument("--no-step-scaling", action="store_true",
                   help="disable doubling of steps for r >= 128")
    p.add_argument("--n-estimators", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--selector-name", default="gnn_prompts",
                   help="selector label in the CSV (change for ablations)")
    p.add_argument("--out", default="results/gnn_prompts.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for name in args.datasets:
        X, y = load_dataset(name)
        for seed in args.seeds:
            X_tr, X_te, y_tr, y_te = fixed_split(X, y, seed)
            teacher_p = teacher_probs(X_tr, y_tr, X_tr, args.n_estimators,
                                      args.device, seed)
            for r in args.r:
                if r >= len(y_tr):
                    continue
                # large-r runs are the underfit ones: give them more steps
                steps = args.steps
                if r >= 128 and not args.no_step_scaling:
                    steps *= 2
                try:
                    t0 = time.perf_counter()
                    X_p, y_p, _ = tune_gnn_prompts(
                        X_tr, y_tr, r, seed=seed, steps=steps, lr=args.lr,
                        k=args.k, hidden=args.hidden, n_layers=args.layers,
                        tau=args.tau, warm_start=not args.no_warm_start,
                        residual=args.residual,
                        device=args.device, verbose=False, teacher_p=teacher_p,
                    )
                    t_select = time.perf_counter() - t0

                    clf = TabPFNClassifier.create_default_for_version(
                        ModelVersion.V2, n_estimators=args.n_estimators,
                        device=args.device, random_state=seed,
                    )
                    t0 = time.perf_counter()
                    clf.fit(X_p, y_p)
                    proba = clf.predict_proba(X_te)
                    t_infer = time.perf_counter() - t0
                except Exception as e:
                    print(f"[{name} seed={seed}] r={r} FAILED: "
                          f"{type(e).__name__}: {e}", flush=True)
                    continue

                if len(np.unique(y_tr)) == 2:
                    auc = roc_auc_score(y_te, proba[:, 1])
                else:
                    auc = roc_auc_score(y_te, proba, multi_class="ovo",
                                        labels=clf.classes_)
                acc = accuracy_score(y_te, proba.argmax(axis=1))

                rows.append({
                    "selector": args.selector_name,
                    "r_requested": r,
                    "r_actual": len(y_p),
                    "n_train": len(y_tr),
                    "n_test": len(y_te),
                    "seed": seed,
                    "roc_auc_ovo": auc,
                    "accuracy": acc,
                    "t_select_s": t_select,
                    "t_fit_predict_s": t_infer,
                    "dataset": name,
                })
                print(f"[{name} seed={seed}] {args.selector_name}  "
                      f"r={len(y_p):4d} auc={auc:.4f} acc={acc:.4f} "
                      f"tune={t_select:.1f}s", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)

    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
