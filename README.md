# Context Compression for Tabular Foundation Models

Compress the `m` in-context training rows of a frozen TabPFN into `r << m`
summary rows, and measure prediction quality against context size, memory,
and inference time.

## Setup

```bash
python -m pip install -r requirements.txt
```

Python >= 3.10. The TabPFN **v2** checkpoint is downloaded on first use; we
pin v2 because newer checkpoints require an interactive HuggingFace license
flow. Datasets are fetched from OpenML via scikit-learn and cached locally.

On a SLURM cluster, prefetch the model and datasets on the login node first
(compute nodes may have no internet access):

```bash
python scripts/prefetch.py
```

## Data and evaluation protocol

- 18 purely-numerical, no-missing-value datasets from OpenML-CC18 (the
  numerical subset of the TabPFN paper's benchmark), listed in `src/data.py`.
- Fixed 50/50 stratified train/test splits, deterministic per seed; seeds
  {0, 1, 2, 3, 4}.
- Context budgets `r` in {8, 16, 32, 64, 128, 256}; runs with `r >= m` are
  skipped.
- Metrics: ROC AUC (one-vs-one) and accuracy. Selection/tuning time and
  fit+predict time are recorded per run.
- Every sweep writes one CSV row per (dataset, seed, selector, r), written
  incrementally so a timeout keeps completed results.

## Compressors

| selector              | summary rows are                                  |
|-----------------------|---------------------------------------------------|
| `full`                | all `m` training rows (upper bound)               |
| `random`              | class-stratified random subsample                 |
| `kmeans_medoid`       | real rows nearest per-class k-means centroids     |
| `kmeans_centroid`     | the per-class k-means centroids themselves        |
| `gnn_prompts`         | GNN-pooled convex combinations (soft attention)   |
| `gnn_prompts_v2`      | as above, sharpened attention + medoid warm start |
| `gnn_prompts_nograph` | v2 pooling with no message passing                |
| `gnn_residual`        | v2 pooling plus a free per-summary offset         |
| `learned_prompts`     | free pseudo-rows optimized directly               |

The learned compressors (`src/prompt_tuning.py`, `src/gnn_compressor.py`)
are trained by distilling the full-context teacher's predictions
(KL + 0.2 x CE) through the frozen TabPFN via its `differentiable_input`
path. TabPFN's weights are never updated.

## Reproducing the results

Each command writes to `results/`. On a GPU add `--device cuda`; SLURM job
scripts for all of them are in `slurm/`.

```bash
python scripts/run_baselines.py --seeds 0 1 2 3 4 --out results/baselines.csv
python scripts/run_prompt_sweep.py --seeds 0 1 2 3 4 --out results/learned_prompts.csv
python scripts/run_gnn_sweep.py --seeds 0 1 2 3 4 --selector-name gnn_prompts_v2 --out results/gnn_prompts_v2.csv
python scripts/run_gnn_sweep.py --seeds 0 1 2 3 4 --residual --selector-name gnn_residual --out results/gnn_residual.csv
python scripts/benchmark_cost.py --out results/cost_gpu.csv
python scripts/analyze_geometry.py --r 16 --out results/geometry.csv
```

Ablation arms of the GNN compressor:

```bash
# soft pooling, no warm start
python scripts/run_gnn_sweep.py --tau 1.0 --no-warm-start --no-step-scaling \
    --selector-name gnn_prompts --out results/gnn_prompts_soft.csv
# no message passing
python scripts/run_gnn_sweep.py --layers 0 \
    --selector-name gnn_prompts_nograph --out results/gnn_prompts_nograph.csv
```

Then build the paper's figures and tables from the CSVs (this also prints the
aggregate statistics and significance tests quoted in the text):

```bash
python scripts/make_paper_assets.py
```

## Compute note

All reported results were produced on a university SLURM cluster, one
consumer GPU (RTX 4090/3090/6000-class) per job, 4 CPU cores, 32 GB RAM.
Each full sweep (18 datasets x 5 seeds x 6 budgets) takes roughly 2 hours;
the cost benchmark and geometry analysis take minutes. The whole paper
reproduces in under one GPU-day. Development ran CPU-only, where the same
sweeps take several hours.

## Repo layout

```
src/data.py               datasets and fixed splits
src/selection.py          selection baselines and per-class budgets
src/sweep.py              shared sweep loop (one CSV row per run)
src/prompt_tuning.py      learned prompts via differentiable TabPFN
src/gnn_compressor.py     kNN graph + attention pooling compressor

scripts/prefetch.py       cache model and datasets before offline runs
scripts/run_baselines.py  selection-baseline sweep
scripts/run_prompt_sweep.py  learned-prompts sweep
scripts/run_gnn_sweep.py  GNN-compressor sweep (and its ablations)
scripts/benchmark_cost.py latency and peak memory vs context size
scripts/analyze_geometry.py  summary geometry vs the real rows
scripts/plot_curves.py    AUC vs context size from one or more CSVs
scripts/make_paper_assets.py  paper figures, tables and statistics
scripts/smoke_prompt_tuning.py  quick end-to-end check

slurm/                    SLURM job scripts for every sweep above
paper/                    NeurIPS-style paper sources and generated assets
results/                  result CSVs and generated plots
```
