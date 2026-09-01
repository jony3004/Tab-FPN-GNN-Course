"""Shared sweep loop over datasets x seeds x context sizes.

A compressor is a callable (X_tr, y_tr, r, seed, teacher_p) -> (X_ctx, y_ctx).
`run_sweep` evaluates the frozen TabPFN on each compressed context and appends
one CSV row per run.
"""

from __future__ import annotations

import os
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import ModelVersion

from src.data import fixed_split, load_dataset

CSV_COLUMNS = [
    "selector", "r_requested", "r_actual", "n_train", "n_test", "seed",
    "roc_auc_ovo", "accuracy", "t_select_s", "t_fit_predict_s", "dataset",
]


def new_classifier(n_estimators: int, device: str, seed: int) -> TabPFNClassifier:
    """Frozen TabPFN v2; newer checkpoints need an interactive license flow."""
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=n_estimators, device=device,
        random_state=seed,
    )


def score(clf, X_te, y_te, n_classes: int) -> tuple[float, float]:
    proba = clf.predict_proba(X_te)
    if n_classes == 2:
        auc = roc_auc_score(y_te, proba[:, 1])
    else:
        auc = roc_auc_score(y_te, proba, multi_class="ovo", labels=clf.classes_)
    return float(auc), float(accuracy_score(y_te, proba.argmax(axis=1)))


def evaluate_context(X_ctx, y_ctx, X_te, y_te, n_classes, n_estimators,
                     device, seed) -> tuple[float, float, float]:
    """Fit the frozen model on a compressed context and score the test set."""
    clf = new_classifier(n_estimators, device, seed)
    t0 = time.perf_counter()
    clf.fit(X_ctx, y_ctx)
    auc, acc = score(clf, X_te, y_te, n_classes)
    return auc, acc, time.perf_counter() - t0


def run_sweep(
    compressors: dict[str, Callable],
    datasets: list[str],
    seeds: list[int],
    r_values: list[int],
    out_csv: str,
    n_estimators: int = 4,
    device: str = "cpu",
    needs_teacher: bool = False,
    include_full: bool = False,
    teacher_estimators: int | None = None,
) -> pd.DataFrame:
    """Run every compressor over datasets x seeds x r, writing rows to out_csv.

    `needs_teacher` computes the full-context teacher once per (dataset, seed)
    and passes it to each compressor. `include_full` additionally records the
    uncompressed context as a reference row. Rows are appended to the CSV as
    they complete, so an interrupted run keeps its results.
    """
    if os.path.dirname(out_csv):
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    first_write = not os.path.exists(out_csv)
    rows = []

    def emit(row: dict) -> None:
        rows.append(row)
        nonlocal first_write
        pd.DataFrame([row])[CSV_COLUMNS].to_csv(
            out_csv, mode="w" if first_write else "a",
            header=first_write, index=False,
        )
        first_write = False

    for name in datasets:
        X, y = load_dataset(name)
        n_classes = len(np.unique(y))
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = fixed_split(X, y, seed)
            teacher_p = None
            if needs_teacher:
                from src.prompt_tuning import teacher_probs
                teacher_p = teacher_probs(
                    X_tr, y_tr, X_tr, teacher_estimators or n_estimators,
                    device, seed,
                )

            jobs = []
            if include_full:
                jobs.append(("full", None, lambda *_: (X_tr, y_tr)))
            jobs += [(sel, r, fn) for sel, fn in compressors.items()
                     for r in r_values if r < len(y_tr)]

            for sel, r, fn in jobs:
                try:
                    t0 = time.perf_counter()
                    X_ctx, y_ctx = fn(X_tr, y_tr, r, seed, teacher_p)
                    t_select = time.perf_counter() - t0
                    auc, acc, t_infer = evaluate_context(
                        X_ctx, y_ctx, X_te, y_te, n_classes, n_estimators,
                        device, seed,
                    )
                except Exception as e:
                    print(f"[{name} seed={seed}] {sel} r={r} FAILED: "
                          f"{type(e).__name__}: {e}", flush=True)
                    continue

                emit({
                    "selector": sel, "r_requested": -1 if r is None else r,
                    "r_actual": len(y_ctx), "n_train": len(y_tr),
                    "n_test": len(y_te), "seed": seed, "roc_auc_ovo": auc,
                    "accuracy": acc, "t_select_s": t_select,
                    "t_fit_predict_s": t_infer, "dataset": name,
                })
                print(f"[{name} seed={seed}] {sel:16s} r={len(y_ctx):4d} "
                      f"auc={auc:.4f} acc={acc:.4f} t={t_select:.1f}s",
                      flush=True)

    print(f"\nWrote {len(rows)} rows to {out_csv}")
    return pd.DataFrame(rows)
