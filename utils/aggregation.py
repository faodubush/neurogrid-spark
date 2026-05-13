# Submission copy — CS4074 Big Data Analytics, Spring 2026
"""
Aggregation primitives used by the District and City tiers.
neurogrid-spark-submission/utils/aggregation.py

Implements the two reductions the paper calls out explicitly:

  * `weighted_fedavg(updates, weights)` — Phase 2 / Phase 3 of Algorithm 3:
        W = sum_k (n_k / N) * Delta theta_k
    The per-agent weight is the data-quality score q_k (number of valid
    samples that contributed to the local round, scaled to a probability).

  * `trimmed_mean(updates)` — Step 4 of the Byzantine pipeline: average the
    surviving (clipped + Krum-accepted) updates element-wise. We deliberately
    keep this as a standalone helper so tests can validate it independently
    of the gRPC servicer.
"""
from __future__ import annotations

import torch


def _check_aligned(updates: list[dict[str, torch.Tensor]]) -> list[str]:
    if not updates:
        raise ValueError("No updates to aggregate.")
    keys = list(updates[0].keys())
    keyset = set(keys)
    for u in updates[1:]:
        if set(u.keys()) != keyset:
            raise ValueError("All updates must share the same parameter keys.")
    return keys


def weighted_fedavg(
    updates: list[dict[str, torch.Tensor]],
    weights: list[float] | None = None,
) -> dict[str, torch.Tensor]:
    keys = _check_aligned(updates)
    n = len(updates)
    if weights is None:
        weights = [1.0] * n
    if len(weights) != n:
        raise ValueError("weights length must match updates length.")
    total = sum(weights)
    if total <= 0:
        raise ValueError("Sum of weights must be positive.")
    norm = [w / total for w in weights]

    out: dict[str, torch.Tensor] = {}
    for k in keys:
        stacked = torch.stack([u[k].detach().float() for u in updates], dim=0)
        w = torch.tensor(norm, dtype=stacked.dtype).reshape(
            (-1,) + (1,) * (stacked.dim() - 1)
        )
        out[k] = (stacked * w).sum(dim=0)
    return out


def trimmed_mean(
    updates: list[dict[str, torch.Tensor]],
    trim_ratio: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Coordinate-wise trimmed mean. With trim_ratio=0 this reduces to mean."""
    keys = _check_aligned(updates)
    n = len(updates)
    cut = int(trim_ratio * n)

    out: dict[str, torch.Tensor] = {}
    for k in keys:
        stacked = torch.stack([u[k].detach().float() for u in updates], dim=0)
        if cut > 0 and n - 2 * cut >= 1:
            sorted_, _ = torch.sort(stacked, dim=0)
            out[k] = sorted_[cut : n - cut].mean(dim=0)
        else:
            out[k] = stacked.mean(dim=0)
    return out
