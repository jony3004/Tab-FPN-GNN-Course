# Context Compression for Tabular Foundation Models

Compress the m in-context training rows of a frozen TabPFN into r << m
summary rows/tokens, and measure prediction quality vs. context size,
memory, and inference time.

## Setup

```bash
python -m pip install -r requirements.txt
```

Python >= 3.9. The TabPFN **v2** checkpoint (the model of the ICLR'23 /
Nature papers) is downloaded automatically on first use — we pin v2 because
newer checkpoints require an interactive HuggingFace license flow. Datasets
are fetched from OpenML via scikit-learn and cached locally.

## Data & evaluation protocol

- 18 purely-numerical, no-missing-value datasets from OpenML-CC18
  (the TabPFN paper's main benchmark subset), listed in `src/data.py`.
- Fixed 50/50 stratified train/test splits, deterministic per seed;
  seeds {0, 1, 2} by default.
- Metrics: ROC AUC (OVO for multiclass) and accuracy; wall-clock select
  and fit+predict times are recorded per run.

## Week 1: frozen TabPFN + selection baselines

Context-selection baselines (`src/selection.py`):

| selector          | description                                            |
|-------------------|--------------------------------------------------------|
| `full`            | all m training rows (upper bound)                      |
| `random`          | class-stratified random subsample of r rows            |
| `kmeans_centroid` | per-class k-means; contexts are synthetic centroids    |
| `kmeans_medoid`   | per-class k-means; contexts are nearest real rows      |

Reproduce the main table/figure:

```bash
python scripts/run_week1.py --out results/week1_baselines.csv
python scripts/plot_week1.py --csv results/week1_baselines.csv
```

Options: `--datasets`, `--seeds`, `--r` (context sizes, default
8 16 32 64 128 256), `--n-estimators` (TabPFN ensemble size, default 4),
`--device cuda` on a GPU machine.

## Week 2: learned prompts (in progress)

`src/prompt_tuning.py` learns r free pseudo-rows by gradient descent
through the frozen TabPFN (via the package's `differentiable_input`
path), distilling the full-context teacher's predictions (KL + CE loss),
warm-started from k-means centroids. Quick check:

```bash
python scripts/smoke_prompt_tuning.py --dataset diabetes --r 16 --steps 30
```

This is the non-graph ablation anchor for the GNN compressor (Week 3+).

## Compute note

All results in `results/` were produced on a single machine, CPU-only
(TabPFN v2, n_estimators=4). The full Week-1 sweep (18 datasets x 3 seeds
x 19 runs) takes several hours on CPU; on one consumer GPU it takes well
under an hour.

## Repo layout

```
src/data.py           datasets + fixed splits
src/selection.py      context-selection baselines
src/evaluate.py       benchmark harness (CSV per-run results)
src/prompt_tuning.py  learned prompts via differentiable TabPFN (week 2)
scripts/run_week1.py  run the baseline sweep
scripts/plot_week1.py plot AUC vs context size r
scripts/smoke_prompt_tuning.py  end-to-end prompt-tuning check
```
