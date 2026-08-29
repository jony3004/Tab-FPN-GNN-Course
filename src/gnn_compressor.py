"""Week 3: GNN context compressor for TabPFN.

Pipeline: kNN graph over training rows -> GraphSAGE-style message passing ->
per-class soft-attention pooling to r summary rows (convex combinations of
real rows, weighted in standardized feature space) -> frozen TabPFN.
Trained end-to-end through the frozen TabPFN with the same distillation loss
as free learned prompts (src/prompt_tuning.py), so the comparison between the
two isolates the contribution of the graph + pooling inductive bias.

Pure PyTorch (dense adjacency): no torch_geometric dependency needed for
m <= ~2000 context rows.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn

from src.prompt_tuning import make_student, teacher_probs
from src.selection import allocate_per_class


def knn_adjacency(X_std: torch.Tensor, k: int) -> torch.Tensor:
    """Symmetrized kNN graph with self-loops, row-normalized (dense [m, m])."""
    m = len(X_std)
    d = torch.cdist(X_std, X_std)
    d.fill_diagonal_(float("inf"))
    k_eff = min(k, m - 1)
    knn_idx = d.topk(k_eff, largest=False).indices  # [m, k]
    A = torch.zeros(m, m, device=X_std.device)
    A.scatter_(1, knn_idx, 1.0)
    A = ((A + A.T) > 0).float()
    A.fill_diagonal_(1.0)  # self-loops
    return A / A.sum(1, keepdim=True)


class GNNCompressor(nn.Module):
    """kNN-graph message passing + per-class attention pooling to r rows."""

    def __init__(self, d_in: int, n_classes: int, class_budgets: dict[int, int],
                 hidden: int = 64, n_layers: int = 2, tau: float = 0.1,
                 residual: bool = False):
        super().__init__()
        self.n_classes = n_classes
        self.class_budgets = class_budgets
        dims = [d_in + n_classes] + [hidden] * n_layers
        self.layers = nn.ModuleList(
            nn.Linear(2 * dims[i], dims[i + 1]) for i in range(n_layers)
        )
        # With n_layers=0 there is no message passing: queries attend directly
        # over the raw node features [x || onehot(y)]. This is the
        # "pooling-without-graph" ablation that isolates the graph's
        # contribution from the attention-pooling mechanism itself.
        emb_dim = dims[-1]
        # r_c learnable cluster queries per class; each query attends over the
        # class's node embeddings to produce one summary row.
        self.queries = nn.ParameterDict({
            str(c): nn.Parameter(torch.randn(r_c, emb_dim) * 0.1)
            for c, r_c in class_budgets.items()
        })
        self.scale = emb_dim ** -0.5
        # Pooling temperature: tau < 1 sharpens attention so summaries stay
        # close to real rows (near-uniform attention averages whole classes,
        # which shrinks class spread and miscalibrates TabPFN: high AUC, low
        # accuracy — the same pathology as kmeans_centroid).
        self.tau = tau
        # Optional free offset added to each pooled summary. With residual
        # off, summaries are strictly convex combinations of real rows; with
        # it on (zero-initialized, so training starts from the pooled
        # solution) they may leave the data hull. This tests directly whether
        # the convex-combination constraint -- rather than the absence of
        # structure -- is what caps pooled summaries below free prompts.
        self.residual = residual
        self.deltas = nn.ParameterDict({
            str(c): nn.Parameter(torch.zeros(r_c, d_in))
            for c, r_c in class_budgets.items()
        }) if residual else None

    def embed(self, X_std: torch.Tensor, A_hat: torch.Tensor,
              y: torch.Tensor) -> torch.Tensor:
        """Node embeddings H after message passing ([m, hidden])."""
        H = torch.cat([X_std, nn.functional.one_hot(y, self.n_classes).float()],
                      dim=-1)
        for lin in self.layers:
            H = torch.relu(lin(torch.cat([H, A_hat @ H], dim=-1)))
        return H

    def forward(self, X_std: torch.Tensor, A_hat: torch.Tensor,
                y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (X_prompt [r, d] in standardized space, y_prompt [r])."""
        H = self.embed(X_std, A_hat, y)

        Xs, ys = [], []
        for c, r_c in self.class_budgets.items():
            mask = y == c
            logits = self.queries[str(c)] @ H[mask].T * self.scale / self.tau
            S = torch.softmax(logits, dim=-1)  # [r_c, m_c] weights over nodes
            summ = S @ X_std[mask]             # convex combos of real rows
            if self.residual:
                summ = summ + self.deltas[str(c)]
            Xs.append(summ)
            ys.append(torch.full((r_c,), c, dtype=torch.long,
                                 device=X_std.device))
        return torch.cat(Xs), torch.cat(ys)

    @torch.no_grad()
    def warm_start_queries(self, X_std: torch.Tensor, A_hat: torch.Tensor,
                           y: torch.Tensor, seed: int = 0) -> None:
        """Initialize queries from GNN embeddings of per-class k-means medoids.

        With sharp tau, initial attention then peaks on the medoids'
        neighborhoods, so step 0 approximates a graph-aware medoid selection
        instead of 'every summary is the class mean'.
        """
        H = self.embed(X_std, A_hat, y)
        for c, r_c in self.class_budgets.items():
            mask = y == c
            X_c = X_std[mask].cpu().numpy()
            if r_c >= len(X_c):
                nearest = np.arange(len(X_c))
            else:
                km = KMeans(n_clusters=r_c, random_state=seed,
                            n_init=10).fit(X_c)
                d = ((X_c[None, :, :]
                      - km.cluster_centers_[:, None, :]) ** 2).sum(-1)
                nearest = d.argmin(axis=1)  # keep duplicates: need exactly r_c
            self.queries[str(c)].data.copy_(H[mask][nearest])


def tune_gnn_prompts(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    r: int,
    seed: int = 0,
    steps: int = 100,
    lr: float = 0.01,
    ce_weight: float = 0.2,
    n_estimators: int = 2,
    device: str = "cpu",
    query_batch: int = 256,
    k: int = 10,
    hidden: int = 64,
    n_layers: int = 2,
    tau: float = 0.1,
    warm_start: bool = True,
    residual: bool = False,
    verbose: bool = True,
    teacher_p: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Train the GNN compressor by distillation. Returns (X_p, y_p, losses).

    Mirrors prompt_tuning.tune_prompts: same loss, same student, same output
    format (pseudo-rows in original data space + integer labels).
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dev = torch.device(device)

    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    X_std = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=dev)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=dev)
    A_hat = knn_adjacency(X_std, k)

    budgets = allocate_per_class(y_tr, r)
    model = GNNCompressor(X_tr.shape[1], len(np.unique(y_tr)), budgets,
                          hidden=hidden, n_layers=n_layers, tau=tau,
                          residual=residual).to(dev)
    if warm_start:
        model.warm_start_queries(X_std, A_hat, y_t, seed=seed)

    if teacher_p is None:
        teacher_p = teacher_probs(X_tr, y_tr, X_tr, max(n_estimators, 4),
                                  device, seed)
    t_probs = torch.tensor(teacher_p, dtype=torch.float32,
                           device=dev).clamp_min(1e-8)

    student = make_student(n_estimators, device, seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []

    # Track the best parameters seen; the sharp temperature scales query
    # gradients by 1/tau, so an occasional step can blow up (NaN loss) or
    # collapse all prompts onto one row, which TabPFN rejects ("all features
    # constant"). We recover by reverting to the best state instead of dying.
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_loss = float("inf")

    for step in range(steps):
        idx = rng.choice(len(X_std), size=min(query_batch, len(X_std)),
                         replace=False)
        idx_t = torch.tensor(idx, dtype=torch.long, device=dev)

        try:
            X_p, y_p = model(X_std, A_hat, y_t)
            if not torch.isfinite(X_p).all():
                raise FloatingPointError("non-finite prompts")
            student.fit_with_differentiable_input(X_p, y_p)
            probs = student.forward(X_std[idx_t], use_inference_mode=True)
            probs = probs.clamp_min(1e-8)

            t = t_probs[idx_t]
            kl = (t * (t.log() - probs.log())).sum(-1).mean()
            ce = torch.nn.functional.nll_loss(probs.log(), y_t[idx_t])
            loss = kl + ce_weight * ce
        except Exception as e:  # degenerate prompts or blown-up params
            if verbose:
                print(f"  step {step:4d} diverged ({type(e).__name__}); "
                      f"reverting to best state", flush=True)
            model.load_state_dict(best_state)
            opt = torch.optim.Adam(model.parameters(), lr=lr / 2)
            continue

        if not torch.isfinite(loss):
            model.load_state_dict(best_state)
            opt = torch.optim.Adam(model.parameters(), lr=lr / 2)
            continue

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if verbose and (step % 10 == 0 or step == steps - 1):
            print(f"  step {step:4d} loss={loss:.4f} (kl={kl:.4f}, ce={ce:.4f})",
                  flush=True)

    model.load_state_dict(best_state)
    with torch.no_grad():
        X_p, y_p = model(X_std, A_hat, y_t)
    X_out = (X_p.cpu().numpy() * sd + mu).astype(np.float64)
    return X_out, y_p.cpu().numpy().astype(np.int64), losses
