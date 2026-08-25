#!/bin/bash
#SBATCH --partition=rtx4090
#SBATCH --time=0-06:00:00
#SBATCH --job-name=tabctx_gnn1r
#SBATCH --output=gnn1r-%J.out
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=cs-1080-[01-05],cs-2080-[01-05],dt-2080-[06-19],ee-l40s-[01-02],ise-1080-01,ise-2080-[01-03],cs-cpu-[05-08],ise-pheno-[01-12],cs-pheno-[01-12],ise-3090-[02-04],cs-3090-[01-06],ise-4090-[01-21],ise-cpu256-[02-32],cs-4090-[01-10],ise-6000p-[01-02],cs-6000-02

module load anaconda
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate tabctx 2>/dev/null || true
PY="$HOME/.conda/envs/tabctx/bin/python"
echo "Using python: $PY ($($PY --version))"

export TABPFN_MODEL_CACHE_DIR="$HOME/.cache/tabpfn"
export SCIKIT_LEARN_DATA="$HOME/scikit_learn_data"

cd "$SLURM_SUBMIT_DIR"

# Resume of the v1 (soft ablation) GNN sweep, which crashed at pc1 r=256
# before the robustness guards existed. Reruns pc1 in full (its partial
# seed-0 rows are dropped in the merge below) plus the 6 datasets that never
# ran. IMPORTANT: the script's defaults are now the v2 config, so the v1
# configuration is pinned explicitly: tau=1.0 (soft), no warm start, flat
# 100 steps.
"$PY" scripts/run_gnn_sweep.py \
    --device cuda \
    --seeds 0 1 2 3 4 \
    --tau 1.0 --no-warm-start --no-step-scaling \
    --datasets pc1 banknote-authentication blood-transfusion-service-center \
               qsar-biodeg wdbc steel-plates-fault \
               climate-model-simulation-crashes \
    --out results/gnn_prompts_part2.csv

# Merge: completed part of the original run (minus partial pc1) + this run.
"$PY" - <<'EOF'
import pandas as pd
p1 = pd.read_csv("results/gnn_prompts.csv")
p2 = pd.read_csv("results/gnn_prompts_part2.csv")
merged = pd.concat([p1[p1.dataset != "pc1"], p2], ignore_index=True)
merged.to_csv("results/gnn_prompts_full.csv", index=False)
print(f"merged: {len(merged)} rows, {merged.dataset.nunique()} datasets")
EOF

"$PY" scripts/plot_week1.py \
    --csv results/week1_baselines.csv results/learned_prompts.csv results/gnn_prompts_full.csv \
    --out results/week3_auc_vs_r.png

echo "=== DONE ==="
