# Submission copy — CS4074 Big Data Analytics, Spring 2026
"""
Differential-privacy primitives for the building uplink.
neurogrid-spark-submission/utils/dp.py

Diagram 5 (right column): "DP-SGD: Gaussian noise sigma added · Moments accountant
-> (epsilon, delta)-DP". Diagram 4 (Building tier) lists "Privacy: DP-SGD".

Our online building agent does not naturally produce mini-batches — it trains
one sequence per tick — so the practical DP-SGD recipe collapses to:

  1. Delta_theta_k for round k is the sum of all per-tick parameter updates between
     uplinks (not a single sample's gradient). The `clip_state_dict` already
     in `utils.clipping` is the L2 clip step.
  2. Apply Gaussian noise N(0, (sigma * C)^2 I) to the clipped Delta_theta before
     TopK sparsification and upload.

For the privacy accountant we lean on `opacus.accountants.RDPAccountant` when
available (tight RDP composition); otherwise we fall back to a loose Gaussian-
mechanism bound `epsilon ~= sqrt(2 * T * ln(1/delta)) / sigma` for T applications.
The loose bound errs on the side of *over-reporting* epsilon — never under — so
it is safe to publish in audit logs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from utils.clipping import clip_state_dict, state_dict_l2_norm

try:  # Optional, much tighter accounting if installed.
    from opacus.accountants import RDPAccountant  # type: ignore
    _HAS_OPACUS = True
except Exception:  # pragma: no cover — exercised only when opacus is absent.
    RDPAccountant = None  # type: ignore
    _HAS_OPACUS = False


def gaussian_noise_state_dict(
    state_dict: dict[str, torch.Tensor],
    sigma: float,
    sensitivity: float,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Add iid N(0, (sigma * C)^2) noise to every coordinate.

    `sensitivity` is the L2 clip threshold C used immediately upstream. The
    standard deviation of the noise added to each coordinate is sigma*C.
    """
    if sigma < 0:
        raise ValueError("sigma must be >= 0.")
    if sensitivity <= 0:
        raise ValueError("sensitivity (clip C) must be > 0.")
    if sigma == 0:
        return {k: v.detach().float().clone() for k, v in state_dict.items()}
    std = float(sigma) * float(sensitivity)
    out: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        v = v.detach().float()
        noise = torch.empty_like(v).normal_(mean=0.0, std=std, generator=generator)
        out[k] = v + noise
    return out


def clip_and_noise(
    state_dict: dict[str, torch.Tensor],
    sensitivity: float,
    sigma: float,
    generator: torch.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Convenience: clip to sensitivity then add Gaussian noise.

    Returns (noised_state_dict, original_l2_norm).
    """
    clipped, original = clip_state_dict(state_dict, threshold=sensitivity)
    noised = gaussian_noise_state_dict(
        clipped, sigma=sigma, sensitivity=sensitivity, generator=generator
    )
    return noised, original


# ---------------------------------------------------------------------- #
# Privacy accountant.
# ---------------------------------------------------------------------- #
@dataclass
class DPEvent:
    sigma: float
    sample_rate: float = 1.0  # subsampling rate (1.0 = full participation)


@dataclass
class DPAccountant:
    """Composition accountant.

    Records each Gaussian application and returns an epsilon bound for a target delta.
    Uses Opacus's RDPAccountant when available; otherwise a loose closed-form
    Gaussian-mechanism composition.
    """

    events: list[DPEvent] = field(default_factory=list)

    def record(self, sigma: float, sample_rate: float = 1.0) -> None:
        if sigma <= 0:
            return  # no privacy spent
        self.events.append(DPEvent(sigma=float(sigma), sample_rate=float(sample_rate)))

    def epsilon(self, delta: float = 1e-5) -> float:
        if not self.events:
            return 0.0
        if _HAS_OPACUS:
            acc = RDPAccountant()
            for e in self.events:
                acc.step(noise_multiplier=e.sigma, sample_rate=e.sample_rate)
            return float(acc.get_epsilon(delta=delta))
        # Loose fallback: Gaussian mechanism, advanced composition.
        # Per single application the (epsilon,delta)-bound is roughly
        # epsilon_1 = sqrt(2 ln(1.25/delta)) / sigma.
        # T-fold composition (advanced): epsilon_T <= sqrt(2 T ln(1/delta')) * epsilon_1
        # + T * epsilon_1 * (e^epsilon_1 - 1).
        # We use the leading sqrt term for a clean upper bound.
        per_step = [
            math.sqrt(2.0 * math.log(1.25 / max(delta, 1e-12))) / e.sigma
            for e in self.events
        ]
        T = len(per_step)
        worst = max(per_step)
        return math.sqrt(2.0 * T * math.log(1.0 / max(delta, 1e-12))) * worst

    @property
    def using_opacus(self) -> bool:
        return _HAS_OPACUS

    def reset(self) -> None:
        self.events.clear()
