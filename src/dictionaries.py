"""Fast O(n 2^n) Kronecker transforms for overcomplete Boolean logical dictionaries.

Supports the three classical centered unit-norm Boolean atom families under the
uniform measure mu = Uniform({0,1}^n):
  - AND (Mobius):       psi^AND_S(x) = prod_{i in S} x_i
  - OR  (co-Mobius):    psi^OR_S(x)  = 1 - prod_{i in S} (1 - x_i)
  - XOR (Walsh-Had.):   psi^XOR_S(x) = (1 - prod_{i in S} (1 - 2 x_i)) / 2
Singletons (|S| = 1) coincide across all three families and are deduplicated.
"""

from __future__ import annotations

import math
import numpy as np

from src.truth_table import popcount_table


class LogicalDictionary:
    """Exact O(n 2^n) inner-product oracle and atom generator on {0,1}^n."""

    def __init__(self, n: int = 16, d_max: int = 5):
        if not (1 <= d_max <= n):
            raise ValueError(f"Require 1 <= d_max <= n, got d_max={d_max}, n={n}")
        self.n = n
        self.m = 1 << n
        self.d_max = d_max
        self.idx = np.arange(self.m, dtype=np.uint32)
        self.popcount = popcount_table(n)
        self.valid_d1 = self.popcount == 1
        self.valid_dmax = (self.popcount >= 1) & (self.popcount <= d_max)

        # Exact L2(mu) norms of centered atoms:
        # ||phi^AND_S|| = ||phi^OR_S|| = sqrt(2^{|S|} - 1) / 2^{|S|}, ||phi^XOR_S|| = 1/2
        self.norm_and = np.ones(self.m, dtype=np.float64)
        self.norm_and[1:] = np.sqrt((2.0 ** self.popcount[1:]) - 1.0) / (2.0 ** self.popcount[1:])

    def fwht_mean(self, r: np.ndarray) -> np.ndarray:
        """Return E[chi_S(x) r(x)] for all masks S, where chi_S(x) = (-1)^{|x & S|}."""
        a = np.asarray(r, dtype=np.float64).copy()
        for b in range(self.n):
            step = 1 << b
            a = a.reshape(-1, 2, step)
            x0 = a[:, 0, :].copy()
            x1 = a[:, 1, :].copy()
            a[:, 0, :] = x0 + x1
            a[:, 1, :] = x0 - x1
        return a.reshape(self.m) / self.m

    def superset_mean(self, r: np.ndarray) -> np.ndarray:
        """Return E[1_{x >= S} r(x)] = 2^{-n} sum_{x supseteq S} r(x) for all masks S."""
        a = np.asarray(r, dtype=np.float64).copy()
        for b in range(self.n):
            step = 1 << b
            a = a.reshape(-1, 2, step)
            a[:, 0, :] += a[:, 1, :]
        return a.reshape(self.m) / self.m

    def corr_and(self, r_centered: np.ndarray) -> np.ndarray:
        """Exact <bar_phi^AND_S, r> for mean-centered r (E[r] = 0)."""
        return self.superset_mean(r_centered) / self.norm_and

    def corr_or(self, r_centered: np.ndarray) -> np.ndarray:
        """Exact <bar_phi^OR_S, r> for mean-centered r (E[r] = 0)."""
        # psi^OR_S(x) = 1 - 1_{(~x) >= S}; since E[r]=0, <psi^OR_S, r> = -superset_mean(r[::-1])
        return -self.superset_mean(r_centered[::-1]) / self.norm_and

    def corr_xor(self, r_centered: np.ndarray) -> np.ndarray:
        """Exact <bar_phi^XOR_S, r> for mean-centered r (E[r] = 0)."""
        # psi^XOR_S(x) = (1 - chi_S(x))/2, ||phi^XOR_S|| = 1/2 => bar_phi^XOR_S = -chi_S
        return -self.fwht_mean(r_centered)

    def make_atom(self, kind: str, mask: int) -> np.ndarray:
        """Construct exact unit-norm centered atom vector of length 2^n."""
        mask = int(mask)
        if kind in ("LIN", "AND"):
            raw = ((self.idx & mask) == mask).astype(np.float64)
        elif kind == "OR":
            raw = ((self.idx & mask) != 0).astype(np.float64)
        elif kind == "XOR":
            v = self.idx & mask
            p = np.zeros(self.m, dtype=np.uint32)
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                p ^= ((v & lsb) != 0).astype(np.uint32)
                tmp ^= lsb
            raw = p.astype(np.float64)
        else:
            raise ValueError(f"Unknown atom kind: {kind!r}")
        centered = raw - raw.mean()
        norm = math.sqrt(float(np.dot(centered, centered)) / self.m)
        if norm == 0.0:
            raise ValueError(f"Degenerate atom kind={kind}, mask={mask}")
        return centered / norm


def dictionary_size(families: tuple[str, ...], n: int = 16, d_max: int = 5) -> int:
    """Exact deduplicated dictionary size |D^{<=d}_A| (singletons counted once)."""
    if families == ("LIN",):
        return n
    higher = sum(math.comb(n, s) for s in range(2, d_max + 1))
    return n + len(families) * higher


def bits_per_atom(families: tuple[str, ...], n: int = 16, d_max: int = 5) -> float:
    """Index description cost log2(|D|) in bits per selected atom."""
    return math.log2(dictionary_size(families, n=n, d_max=d_max))


STANDARD_DICTIONARIES: dict[str, tuple[str, ...]] = {
    "Linear": ("LIN",),
    "XOR": ("XOR",),
    "AND": ("AND",),
    "OR": ("OR",),
    "AND+OR": ("AND", "OR"),
    "AND+OR+XOR": ("AND", "OR", "XOR"),
}
