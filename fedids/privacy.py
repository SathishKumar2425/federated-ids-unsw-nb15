"""Clipping, Gaussian noise, RDP accountant and numerical pairwise-mask secure aggregation."""
from __future__ import annotations

import math

import numpy as np

ALPHAS = [1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512]


def clip_update(delta: np.ndarray, c: float):
    """Eq. (2): delta * min(1, C / ||delta||_2). Returns (clipped, original norm)."""
    n = float(np.linalg.norm(delta))
    return delta * min(1.0, c / max(n, 1e-12)), n


def rdp_gaussian(sigma: float, steps: int, alpha: float) -> float:
    """Renyi DP of `steps` compositions of the Gaussian mechanism (noise multiplier sigma)."""
    return steps * alpha / (2.0 * sigma ** 2)


def epsilon(sigma: float, steps: int, delta: float = 1e-5) -> float:
    """(eps, delta)-DP from RDP using the tight conversion of Balle et al. (2020)."""
    if sigma <= 0 or steps == 0:
        return float("inf") if sigma <= 0 else 0.0
    best = float("inf")
    for a in ALPHAS:
        e = rdp_gaussian(sigma, steps, a) + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
        best = min(best, e)
    return max(best, 0.0)


def sigma_for_epsilon(target_eps: float, steps: int, delta: float = 1e-5) -> float:
    """Smallest noise multiplier whose cumulative epsilon after `steps` rounds is <= target."""
    lo, hi = 1e-2, 1e3
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if epsilon(mid, steps, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


class PairwiseMasker:
    """Numerical simulation of Bonawitz-style pairwise-mask secure aggregation.

    Client i adds  +m_ij for every j > i  and  -m_ji for every j < i, where m_ij is
    drawn from a PRG seeded with the shared pair seed. Summed over all clients the
    masks cancel, so the server learns only the aggregate. This is an arithmetic
    simulation: there is no key agreement, no dropout recovery and no protection
    against malicious parties.
    """

    def __init__(self, n_clients: int, dim: int, seed: int, scale: float = 1.0):
        self.n, self.dim, self.seed, self.scale = n_clients, dim, seed, scale

    def _pair_mask(self, i, j, rnd):
        rng = np.random.default_rng([self.seed, rnd, i, j])
        return rng.standard_normal(self.dim) * self.scale

    def mask(self, i: int, update: np.ndarray, rnd: int) -> np.ndarray:
        out = update.astype(np.float64).copy()
        for j in range(self.n):
            if j > i:
                out += self._pair_mask(i, j, rnd)
            elif j < i:
                out -= self._pair_mask(j, i, rnd)
        return out

    @property
    def key_exchange_bytes(self) -> int:
        """Per-round pairwise seed traffic (32-byte seed per ordered pair, both directions)."""
        return self.n * (self.n - 1) * 32 * 2
