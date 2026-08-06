"""Evaluation harness: datasets x seeds x selectors x context sizes.

Writes one CSV row per run with ROC AUC (OVO), accuracy, timings, and the
actual context size used.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import ModelVersion

from src.data import fixed_split, load_dataset
from src.selection import SELECTORS


def evaluate_once(
    X_tr, y_tr, X_te, y_te, selector: str, r, seed: int,
    n_estimators: int = 4, device: str = "cpu",
) -> dict:
    t0 = time.perf_counter()
    X_ctx, y_ctx = SELECTORS[selector](X_tr, y_tr, r, seed=seed)
    t_select = time.perf_counter() - t0

    # Pin the ungated TabPFN v2 checkpoint (the model of the ICLR'23/Nature
    # papers). Newer checkpoints (v2.5+) require an interactive HF license
    # flow, which breaks headless runs.
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=n_estimators, device=device,
        random_state=seed,
    )
    t0 = time.perf_counter()
    clf.fit(X_ctx, y_ctx)
    proba = clf.predict_proba(X_te)
    t_infer = time.perf_counter() - t0

    n_classes = len(np.unique(y_tr))
    if n_classes == 2:
        auc = roc_auc_score(y_te, proba[:, 1])
    else:
        auc = roc_auc_score(y_te, proba, multi_class="ovo", labels=clf.classes_)
    acc = accuracy_score(y_te, proba.argmax(axis=1))

    return {
        "selector": selector,
        "r_requested": -1 if r is None else r,
        "r_actual": len(y_ctx),
        "n_train": len(y_tr),
        "n_test": len(y_te),
        "seed": seed,
        "roc_auc_ovo": auc,
        "accuracy": acc,
        "t_select_s": t_select,
        "t_fit_predict_s": t_infer,
    }


def run_benchmark(
    datasets: list[str],
    seeds: list[int],
    selectors: list[str],
    r_values: list[int],
    n_estimators: int = 4,
    device: str = "cpu",
    out_csv: str | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    rows = []
    for name in datasets:
        X, y = load_dataset(name)
        for seed in seeds:
            X_tr, X_te, y_tr, y_te = fixed_split(X, y, seed)
            runs = [("full", None)]
            runs += [
                (sel, r)
                for sel in selectors if sel != "full"
                for r in r_values if r < len(y_tr)
            ]
            for sel, r in runs:
                res = evaluate_once(
                    X_tr, y_tr, X_te, y_te, sel, r, seed,
                    n_estimators=n_estimators, device=device,
                )
                res["dataset"] = name
                rows.append(res)
                if verbose:
                    print(
                        f"[{name} seed={seed}] {sel:16s} r={res['r_actual']:4d} "
                        f"auc={res['roc_auc_ovo']:.4f} acc={res['accuracy']:.4f} "
                        f"t={res['t_fit_predict_s']:.1f}s",
                        flush=True,
                    )
                if out_csv is not None:
                    pd.DataFrame(rows).to_csv(out_csv, index=False)
    return pd.DataFrame(rows)
