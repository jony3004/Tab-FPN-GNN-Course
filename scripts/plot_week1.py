"""Plot the Week-1 headroom curve: ROC AUC vs. context size r.

Aggregates over datasets and seeds. The 'full' selector is drawn as a
horizontal reference line at each dataset's full context size.

Usage:
    python scripts/plot_week1.py --csv results/week1_baselines.csv
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", nargs="+", default=["results/week1_baselines.csv"],
                   help="one or more result CSVs (concatenated before plotting)")
    p.add_argument("--out", default="results/week1_auc_vs_r.png")
    p.add_argument("--metric", default="roc_auc_ovo",
                   choices=["roc_auc_ovo", "accuracy"])
    args = p.parse_args()

    df = pd.concat([pd.read_csv(c) for c in args.csv], ignore_index=True)
    # mean over seeds per (dataset, selector, r), then mean over datasets
    per_ds = (
        df.groupby(["dataset", "selector", "r_requested"])[args.metric]
        .mean().reset_index()
    )
    agg = (
        per_ds.groupby(["selector", "r_requested"])[args.metric]
        .agg(["mean", "sem", "count"]).reset_index()
    )

    fig, ax = plt.subplots(figsize=(7, 4.5))
    full = agg[agg.selector == "full"]
    if len(full):
        ax.axhline(full["mean"].iloc[0], color="black", ls="--", lw=1.5,
                   label=f"full context ({full['mean'].iloc[0]:.4f})")
    for sel, g in agg[agg.selector != "full"].groupby("selector"):
        g = g.sort_values("r_requested")
        ax.errorbar(g.r_requested, g["mean"], yerr=1.96 * g["sem"].fillna(0),
                    marker="o", capsize=3, label=sel)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context size r (log scale)")
    ax.set_ylabel(f"mean {args.metric} (95% CI over datasets)")
    n_ds = df.dataset.nunique()
    n_seeds = df.seed.nunique()
    ax.set_title(f"TabPFN: prediction quality vs. context size "
                 f"({n_ds} datasets, {n_seeds} seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
