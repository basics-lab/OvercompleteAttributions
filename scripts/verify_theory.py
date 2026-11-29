"""Numerical verification of Propositions 1 and 2 from Section III-C."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dictionaries import LogicalDictionary
from src.omp import run_omp


def main() -> None:
    # 1. Verify Proposition 1 on disjoint |S_l| >= 2 mixtures at n=10, d=4
    dic = LogicalDictionary(n=10, d_max=4)
    rng = np.random.default_rng(42)
    supports = [
        (1 << 0) | (1 << 1),
        (1 << 2) | (1 << 3) | (1 << 4),
        (1 << 5) | (1 << 6),
        (1 << 7) | (1 << 8) | (1 << 9),
    ]
    exact_hits = 0
    n_trials = 50
    for _ in range(n_trials):
        kinds = rng.choice(["AND", "OR", "XOR"], size=4)
        weights = rng.choice([-1.0, 1.0], size=4) * rng.uniform(0.3, 2.0, size=4)
        f = sum(w * dic.make_atom(k, m) for k, m, w in zip(kinds, supports, weights))
        res = run_omp(f, ("AND", "OR", "XOR"), dictionary=dic, k_max=4)
        if {(res.gates[i], int(res.masks[i])) for i in range(4)} == set(zip(kinds, supports)):
            exact_hits += 1
    print(f"[Prop. 1] Disjoint mixed AND/OR/XOR exact recovery: {exact_hits}/{n_trials}")

    # 2. Verify spark(D) = 3 normalized dependency & Gram spectrum {0, 4/3, 5/3}
    dic6 = LogicalDictionary(n=6, d_max=3)
    pair = (1 << 0) | (1 << 1)
    Phi3 = np.column_stack([dic6.make_atom(k, pair) for k in ("AND", "OR", "XOR")])
    eigs = np.sort(np.linalg.eigvalsh((Phi3.T @ Phi3) / dic6.m))
    print(f"[Spark=3] Pairwise {{AND,OR,XOR}} Gram eigenvalues: {np.round(eigs, 6)}")


if __name__ == "__main__":
    main()
