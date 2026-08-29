"""Where do compressed summaries live relative to the real data?

Measures, in standardized feature space, how far each summary row sits from
the training distribution:
  * d_nn   : distance to the nearest real training row
  * spread : mean pairwise distance among summaries of the same class,
             relative to the real within-class spread (1.0 = matches data)

Motivation: pooled summaries are convex combinations of real rows, so they
are confined to the data hull and shrink within-class spread (the mechanism
behind the AUC/accuracy divergence). Free prompts are unconstrained. This
script quantifies both, explaining *why* the methods rank as they do.

Usage:
    python scripts/analyze_geometry.py --device cuda --r 16
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import CC18_NUMERICAL_18, fixed_split, load_dataset  # noqa: E402
from src.gnn_compressor import tune_gnn_prompts  # noqa: E402
from src.prompt_tuning import teacher_probs, tune_prompts  # noqa: E402
from src.selection import select_kmeans_centroid, select_kmeans_medoid  # noqa: E402


def geometry(X_p, y_p, X_tr, y_tr) -> dict:
    """Summary-vs-data geometry in standardized space."""
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    P, T = (X_p - mu) / sd, (X_tr - mu) / sd
    d = np.sqrt(((P[:, None, :] - T[None, :, :]) ** 2).sum(-1))
    d_nn = d.min(axis=1)

    ratios = []
    for c in np.unique(y_tr):
        Pc, Tc = P[y_p == c], T[y_tr == c]
        if len(Pc) < 2 or len(Tc) < 2:
            continue
        pp = np.sqrt(((Pc[:, None] - Pc[None]) ** 2).sum(-1))
        tt = np.sqrt(((Tc[:, None] - Tc[None]) ** 2).sum(-1))
        denom = tt[np.triu_indices(len(Tc), 1)].mean()
        if denom > 1e-9:
            ratios.append(pp[np.triu_indices(len(Pc), 1)].mean() / denom)
    return {"d_nn_mean": float(d_nn.mean()),
            "spread_ratio": float(np.mean(ratios)) if ratios else np.nan}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+",
                   default=["vehicle", "qsar-biodeg", "steel-plates-fault",
                            "mfeat-karhunen", "diabetes", "wdbc"])
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="results/geometry.csv")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = []
    for name in args.datasets:
        X, y = load_dataset(name)
        X_tr, _, y_tr, _ = fixed_split(X, y, args.seed)
        tp = teacher_probs(X_tr, y_tr, X_tr, 4, args.device, args.seed)

        variants = {
            "kmeans_centroid": lambda: select_kmeans_centroid(
                X_tr, y_tr, args.r, seed=args.seed),
            "kmeans_medoid": lambda: select_kmeans_medoid(
                X_tr, y_tr, args.r, seed=args.seed),
            "gnn_prompts_soft": lambda: tune_gnn_prompts(
                X_tr, y_tr, args.r, seed=args.seed, steps=args.steps,
                tau=1.0, warm_start=False, device=args.device,
                verbose=False, teacher_p=tp)[:2],
            "gnn_prompts_v2": lambda: tune_gnn_prompts(
                X_tr, y_tr, args.r, seed=args.seed, steps=args.steps,
                device=args.device, verbose=False, teacher_p=tp)[:2],
            "gnn_residual": lambda: tune_gnn_prompts(
                X_tr, y_tr, args.r, seed=args.seed, steps=args.steps,
                residual=True, device=args.device, verbose=False,
                teacher_p=tp)[:2],
            "learned_prompts": lambda: tune_prompts(
                X_tr, y_tr, args.r, seed=args.seed, steps=args.steps,
                device=args.device, verbose=False, teacher_p=tp)[:2],
        }
        for sel, fn in variants.items():
            X_p, y_p = fn()
            g = geometry(np.asarray(X_p), np.asarray(y_p), X_tr, y_tr)
            g.update(dataset=name, selector=sel, r=args.r, seed=args.seed)
            rows.append(g)
            print(f"[{name}] {sel:16s} d_nn={g['d_nn_mean']:.3f} "
                  f"spread_ratio={g['spread_ratio']:.3f}", flush=True)
            pd.DataFrame(rows).to_csv(args.out, index=False)

    df = pd.DataFrame(rows)
    print("\n=== mean over datasets ===")
    print(df.groupby("selector")[["d_nn_mean", "spread_ratio"]]
          .mean().round(3).to_string())
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
