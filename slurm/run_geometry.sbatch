#!/bin/bash
#SBATCH --partition=rtx4090
#SBATCH --time=0-00:30:00
#SBATCH --job-name=tabctx_geom
#SBATCH --output=geom-%J.out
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

# Geometry analysis only (~4 min on GPU): distance to nearest real row and
# within-class spread retained, for all summary types including the soft
# pooling variant whose spread collapse the paper attributes the calibration
# failure to.
"$PY" scripts/analyze_geometry.py --device cuda --r 16 --out results/geometry.csv

echo "=== DONE ==="
