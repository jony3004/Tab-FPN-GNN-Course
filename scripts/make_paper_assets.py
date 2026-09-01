"""Generate the paper's figures (PDF) and tables (LaTeX) from result CSVs.

Reads:  results/baselines.csv, results/learned_prompts.csv,
        results/gnn_prompts_soft.csv, results/gnn_prompts_v2.csv,
        results/cost_gpu.csv (optional)
Writes: paper/figures/*.pdf, paper/tables/*.tex, and prints key statistics
        used in the paper text.

Usage: python scripts/make_paper_assets.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

FIG = "paper/figures"
TAB = "paper/tables"
# Values within this margin of the column best are bolded together.
BOLD_TOL = 5e-4
# Dataset names are truncated to fit the table column.
NAME_WIDTH = 28

LABELS = {
    "random": "Random subsample",
    "kmeans_medoid": "$k$-means medoid",
    "kmeans_centroid": "$k$-means centroid",
    "gnn_prompts": "GNN-Pool (soft)",
    "gnn_prompts_soft": "GNN-Pool (soft)",
    "gnn_prompts_v2": "GNN-Pool (sharp+warm)",
    "gnn_prompts_nograph": "Pool, no graph (sharp+warm)",
    "gnn_residual": "GNN-Pool + residual",
    "learned_prompts": "Learned prompts",
}
COLORS = {
    "random": "#999999", "kmeans_medoid": "#E69F00",
    "kmeans_centroid": "#56B4E9", "gnn_prompts": "#CC79A7",
    "gnn_prompts_v2": "#D55E00", "gnn_prompts_nograph": "#0072B2",
    "gnn_residual": "#8B4513", "learned_prompts": "#009E73",
}


def load() -> pd.DataFrame:
    files = ["results/baselines.csv", "results/learned_prompts.csv",
             "results/gnn_prompts_soft.csv", "results/gnn_prompts_v2.csv",
             "results/gnn_prompts_nograph.csv", "results/gnn_residual.csv"]
    return pd.concat([pd.read_csv(f) for f in files if os.path.exists(f)],
                     ignore_index=True)


def curve(df, selector, metric):
    per_ds = (df[df.selector == selector]
              .groupby(["dataset", "r_requested"])[metric].mean().reset_index())
    g = per_ds.groupby("r_requested")[metric].agg(["mean", "sem"])
    return g.index.values, g["mean"].values, 1.96 * g["sem"].values


def fig_main(df):
    full_auc = df[df.selector == "full"].groupby("dataset").roc_auc_ovo.mean().mean()
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.axhline(full_auc, color="black", ls="--", lw=1.2,
               label=f"Full context ({full_auc:.3f})")
    for sel in ["random", "kmeans_medoid", "kmeans_centroid",
                "gnn_prompts_v2", "gnn_residual", "learned_prompts"]:
        x, m, ci = curve(df, sel, "roc_auc_ovo")
        ax.errorbar(x, m, yerr=ci, marker="o", ms=3.5, capsize=2, lw=1.4,
                    color=COLORS[sel], label=LABELS[sel])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context size $r$")
    ax.set_ylabel("mean ROC AUC (OVO)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/auc_vs_r.pdf")
    plt.close(fig)


def fig_ablation(df):
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), sharex=True)
    for ax, metric, name in zip(axes, ["roc_auc_ovo", "accuracy"],
                                ["ROC AUC (OVO)", "Accuracy"]):
        for sel in ["kmeans_centroid", "gnn_prompts", "gnn_prompts_nograph",
                    "gnn_prompts_v2"]:
            x, m, ci = curve(df, sel, metric)
            ax.errorbar(x, m, yerr=ci, marker="o", ms=3, capsize=2, lw=1.3,
                        color=COLORS[sel], label=LABELS[sel])
        full_v = df[df.selector == "full"].groupby("dataset")[metric].mean().mean()
        ax.axhline(full_v, color="black", ls="--", lw=1)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("context size $r$")
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/ablation_calibration.pdf")
    plt.close(fig)


def fig_cost():
    if not os.path.exists("results/cost_gpu.csv"):
        print("NOTE: results/cost_gpu.csv missing -- run "
              "slurm/run_cost_benchmark.sbatch, then rerun this script.")
        return
    c = pd.read_csv("results/cost_gpu.csv")
    fig, ax1 = plt.subplots(figsize=(4.2, 2.8))
    ax1.errorbar(c.m_context, c.time_mean_s, yerr=c.time_std_s, marker="o",
                 ms=3.5, color="#0072B2", label="latency")
    ax1.set_xscale("log", base=2); ax1.set_yscale("log")
    ax1.set_xlabel("context size $m$"); ax1.set_ylabel("fit+predict time (s)",
                                                       color="#0072B2")
    ax2 = ax1.twinx()
    ax2.plot(c.m_context, c.peak_gpu_mem_mb, marker="s", ms=3.5,
             color="#D55E00", label="peak GPU memory")
    ax2.set_ylabel("peak GPU memory (MB)", color="#D55E00")
    ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIG}/cost_vs_m.pdf")
    plt.close(fig)


def table_main(df):
    rs = [8, 16, 32, 64, 128, 256]
    order = ["random", "kmeans_medoid", "kmeans_centroid", "gnn_prompts",
             "gnn_prompts_nograph", "gnn_prompts_v2", "gnn_residual",
             "learned_prompts"]
    per = (df[df.selector != "full"]
           .groupby(["selector", "r_requested"]).roc_auc_ovo.mean().unstack(1))
    full_auc = df[df.selector == "full"].groupby("dataset").roc_auc_ovo.mean().mean()
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             "Method & " + " & ".join(f"$r={r}$" for r in rs) + r" \\",
             r"\midrule"]
    for sel in order:
        vals = []
        for r in rs:
            v = per.loc[sel, r]
            best = per[r].max()
            s = f"{v:.3f}"
            vals.append(rf"\textbf{{{s}}}" if abs(v - best) < BOLD_TOL else s)
        lines.append(f"{LABELS[sel]} & " + " & ".join(vals) + r" \\")
    lines += [r"\midrule",
              rf"Full context ($r{{=}}m$) & \multicolumn{{6}}{{c}}{{{full_auc:.3f}}} \\",
              r"\bottomrule", r"\end{tabular}"]
    with open(f"{TAB}/main_auc.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def table_perdataset(df, r=16):
    order = ["random", "kmeans_centroid", "gnn_prompts_v2", "gnn_residual",
             "learned_prompts"]
    sub = df[(df.r_requested == r) & df.selector.isin(order)]
    per = sub.groupby(["dataset", "selector"]).roc_auc_ovo.mean().unstack(1)
    fullds = df[df.selector == "full"].groupby("dataset").roc_auc_ovo.mean()
    per["full"] = fullds
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Dataset & Random & $k$-means c. & GNN-Pool & +residual & "
             r"Learned & Full \\",
             r"\midrule"]
    for ds in sorted(per.index):
        row = per.loc[ds]
        best = row[order].max()
        cells = []
        for sel in order:
            s = f"{row[sel]:.3f}"
            cells.append(rf"\textbf{{{s}}}" if abs(row[sel] - best) < BOLD_TOL else s)
        name = ds.replace("_", r"\_")[:NAME_WIDTH]
        lines.append(f"{name} & " + " & ".join(cells)
                     + f" & {row['full']:.3f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(f"{TAB}/perdataset_r16.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def table_geometry():
    """Summary geometry: distance to real rows and within-class spread."""
    if not os.path.exists("results/geometry.csv"):
        print("NOTE: results/geometry.csv missing -- skipping geometry table.")
        return
    g = pd.read_csv("results/geometry.csv")
    order = [s for s in ["kmeans_medoid", "kmeans_centroid", "gnn_prompts_soft",
                         "gnn_prompts_v2", "gnn_residual", "learned_prompts"]
             if s in set(g.selector)]
    m = g.groupby("selector")[["d_nn_mean", "spread_ratio"]].mean()
    lines = [r"\begin{tabular}{lcc}", r"\toprule",
             r"Summary type & Dist.\ to nearest real row & Spread retained \\",
             r"\midrule"]
    for sel in order:
        lines.append(f"{LABELS.get(sel, sel)} & {m.loc[sel, 'd_nn_mean']:.2f} "
                     f"& {m.loc[sel, 'spread_ratio']:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(f"{TAB}/geometry.tex", "w") as f:
        f.write("\n".join(lines) + "\n")


def stats(df):
    from scipy.stats import wilcoxon
    print("\n=== stats for paper text ===")
    fullds = df[df.selector == "full"].groupby("dataset").roc_auc_ovo.mean()
    for r in [16, 32]:
        sub = df[df.r_requested == r]
        lp = sub[sub.selector == "learned_prompts"].groupby("dataset").roc_auc_ovo.mean()
        g2 = sub[sub.selector == "gnn_prompts_v2"].groupby("dataset").roc_auc_ovo.mean()
        ng = sub[sub.selector == "gnn_prompts_nograph"].groupby("dataset").roc_auc_ovo.mean()
        sel = (sub[sub.selector.isin(["random", "kmeans_medoid", "kmeans_centroid"])]
               .groupby(["dataset", "selector"]).roc_auc_ovo.mean().groupby("dataset").max())
        print(f"r={r}: learned wins vs best-selection {(lp > sel).sum()}/18 "
              f"(Wilcoxon p={wilcoxon(lp, sel).pvalue:.2e}); "
              f"gnn_v2 wins vs best-selection {(g2 > sel).sum()}/18; "
              f"learned > gnn_v2 on {(lp > g2).sum()}/18")
        if len(ng):
            print(f"       gnn_v2 > no-graph on {(g2 > ng).sum()}/18 "
                  f"(mean diff {(g2 - ng).mean():+.4f}, "
                  f"Wilcoxon p={wilcoxon(g2, ng).pvalue:.2e})")
        rs = sub[sub.selector == "gnn_residual"].groupby("dataset").roc_auc_ovo.mean()
        if len(rs):
            print(f"       residual > gnn_v2 on {(rs > g2).sum()}/18 "
                  f"(mean {(rs - g2).mean():+.4f}, p={wilcoxon(rs, g2).pvalue:.1e}); "
                  f"residual vs learned: {(rs > lp).sum()}/18 "
                  f"(mean {(rs - lp).mean():+.4f}, p={wilcoxon(rs, lp).pvalue:.2f})")
        gap = ((lp - sel) / (fullds - sel).clip(lower=1e-9)).clip(-1, 2)
        print(f"       learned median gap-closed: {gap.median():.0%}")
    for sel in ["kmeans_centroid", "learned_prompts", "gnn_prompts_v2"]:
        t = df[df.selector == sel].t_select_s.mean()
        print(f"mean select/tune time {sel}: {t:.1f}s")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    df = load()
    fig_main(df)
    fig_ablation(df)
    fig_cost()
    table_main(df)
    table_perdataset(df)
    table_geometry()
    stats(df)
    print("\nAssets written to paper/figures and paper/tables")
