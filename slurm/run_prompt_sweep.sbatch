#!/bin/bash
#SBATCH --partition=rtx4090
#SBATCH --time=1-00:00:00
#SBATCH --job-name=tabctx_psweep
#SBATCH --output=psweep-%J.out
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --exclude=cs-1080-[01-05],cs-2080-[01-05],dt-2080-[06-19],ee-l40s-[01-02],ise-1080-01,ise-2080-[01-03],cs-cpu-[05-08],ise-pheno-[01-12],cs-pheno-[01-12],ise-3090-[02-04],cs-3090-[01-06],ise-4090-[01-21],ise-cpu256-[02-32],cs-4090-[01-10],ise-6000p-[01-02],cs-6000-02

module load anaconda
# `source activate` can silently no-op in non-interactive batch shells, so
# activate via conda's shell hook AND pin the env's python by absolute path.
source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
conda activate tabctx 2>/dev/null || true
PY="$HOME/.conda/envs/tabctx/bin/python"
echo "Using python: $PY ($($PY --version))"

export TABPFN_MODEL_CACHE_DIR="$HOME/.cache/tabpfn"
export SCIKIT_LEARN_DATA="$HOME/scikit_learn_data"

cd "$SLURM_SUBMIT_DIR"

# Learned-prompts sweep: 18 datasets x 5 seeds x r in {8..256}, 100 tuning
# steps each. CSV written incrementally, so partial results survive a timeout.
"$PY" scripts/run_prompt_sweep.py \
    --device cuda \
    --seeds 0 1 2 3 4 \
    --out results/learned_prompts.csv

# Combined plot: selection baselines + learned prompts
"$PY" scripts/plot_week1.py \
    --csv results/week1_baselines.csv results/learned_prompts.csv \
    --out results/week2_auc_vs_r.png

echo "=== DONE ==="
