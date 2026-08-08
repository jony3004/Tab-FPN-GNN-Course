"""Week-2 starter: free learned prompts (TuneTables-style) for TabPFN.

Learn r pseudo-rows ("prompts") X_p with fixed class labels y_p such that a
frozen TabPFN conditioned on (X_p, y_p) matches the predictions of the same
TabPFN conditioned on the full training set (knowledge distillation).

This is (a) the strongest non-graph compression baseline and (b) the ablation
anchor for the GNN compressor: the GNN must beat *this* to show that graph
structure helps, not just learned vectors.

Uses the tabpfn package's supported differentiable path:
  - TabPFNClassifier(differentiable_input=True, fit_mode="fit_preprocessors")
  - clf.fit_with_differentiable_input(X_tensor, y_tensor)
  - clf.forward(X_query, use_inference_mode=True)  -> differentiable probs
"""

from __future__ import annotations

import numpy as np
import torch
from tabpfn import TabPFNClassifier
from tabpfn.model_loading import ModelVersion

from src.selection import allocate_per_class, select_kmeans_centroid


def make_student(n_estimators: int, device: str, seed: int) -> TabPFNClassifier:
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        n_estimators=n_estimators,
        device=device,
        random_state=seed,
        differentiable_input=True,
        fit_mode="fit_preprocessors",
        inference_precision=torch.float32,
    )


def teacher_probs(
    X_tr: np.ndarray, y_tr: np.ndarray, X_query: np.ndarray,
    n_estimators: int, device: str, seed: int,
) -> np.ndarray:
    """Full-context TabPFN predictions on the query points (the teacher)."""
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, n_estimators=n_estimators, device=device,
        random_state=seed,
    )
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_query)


def tune_prompts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    r: int,
    seed: int = 0,
    steps: int = 100,
    lr: float = 0.05,
    ce_weight: float = 0.2,
    n_estimators: int = 2,
    device: str = "cpu",
    query_batch: int = 256,
    verbose: bool = True,
    teacher_p: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Optimize r prompt rows by distillation. Returns (X_p, y_p, losses).

    Loss = KL(teacher || student) on query points + ce_weight * CE(true labels).
    Prompts are initialized from per-class k-means centroids (warm start), so
    step 0 corresponds exactly to the kmeans_centroid baseline.
    Pass `teacher_p` (full-context probabilities on X_tr) to reuse a teacher
    across multiple r values for the same dataset/seed.
    """
    rng = np.random.default_rng(seed)
    dev = torch.device(device)

    # Warm start from the kmeans_centroid baseline; labels stay fixed.
    X0, y0 = select_kmeans_centroid(X_tr, y_tr, r, seed=seed)
    # standardize prompt space with train statistics (helps optimization)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    X_p = torch.nn.Parameter(
        torch.tensor((X0 - mu) / sd, dtype=torch.float32, device=dev)
    )
    y_p = torch.tensor(y0, dtype=torch.long, device=dev)

    # Teacher: full-context predictions on all training rows.
    if teacher_p is None:
        teacher_p = teacher_probs(X_tr, y_tr, X_tr, max(n_estimators, 4),
                                  device, seed)
    t_probs = torch.tensor(
        teacher_p, dtype=torch.float32, device=dev,
    ).clamp_min(1e-8)

    X_query = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=dev)
    y_query = torch.tensor(y_tr, dtype=torch.long, device=dev)

    student = make_student(n_estimators, device, seed)
    opt = torch.optim.Adam([X_p], lr=lr)
    losses = []

    for step in range(steps):
        idx = rng.choice(len(X_query), size=min(query_batch, len(X_query)),
                         replace=False)
        idx_t = torch.tensor(idx, dtype=torch.long, device=dev)

        student.fit_with_differentiable_input(X_p, y_p)
        probs = student.forward(X_query[idx_t], use_inference_mode=True)
        probs = probs.clamp_min(1e-8)

        t = t_probs[idx_t]
        kl = (t * (t.log() - probs.log())).sum(-1).mean()
        ce = torch.nn.functional.nll_loss(probs.log(), y_query[idx_t])
        loss = kl + ce_weight * ce

        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if verbose and (step % 10 == 0 or step == steps - 1):
            print(f"  step {step:4d} loss={loss:.4f} (kl={kl:.4f}, ce={ce:.4f})",
                  flush=True)

    # De-standardize back to data space: these are the r learned pseudo-rows.
    X_out = (X_p.detach().cpu().numpy() * sd + mu).astype(np.float64)
    return X_out, y0, losses


def select_learned_prompts(X, y, r, seed=0, **kwargs):
    """Selector-style wrapper so evaluate.py can use learned prompts directly."""
    X_p, y_p, _ = tune_prompts(X, y, r, seed=seed, **kwargs)
    return X_p, y_p
