"""Unit tests verifying fast Kronecker transforms, OMP exactness, and Propositions 1-2."""

import numpy as np
from src.dictionaries import LogicalDictionary, dictionary_size, bits_per_atom
from src.omp import run_omp


def test_dictionary_sizes_n16_d5():
    assert dictionary_size(("LIN",), 16, 5) == 16
    assert dictionary_size(("AND",), 16, 5) == 6884
    assert dictionary_size(("OR",), 16, 5) == 6884
    assert dictionary_size(("XOR",), 16, 5) == 6884
    assert dictionary_size(("AND", "OR"), 16, 5) == 13752
    assert dictionary_size(("AND", "OR", "XOR"), 16, 5) == 20620
    assert abs(bits_per_atom(("AND", "OR", "XOR"), 16, 5) - bits_per_atom(("AND",), 16, 5)) < np.log2(3)


def test_fast_kronecker_transforms_exact():
    dic = LogicalDictionary(n=8, d_max=4)
    rng = np.random.default_rng(0)
    r = rng.normal(size=dic.m)
    r -= r.mean()

    c_and = dic.corr_and(r)
    c_or = dic.corr_or(r)
    c_xor = dic.corr_xor(r)

    for s in range(1, 5):
        masks = np.where(dic.popcount == s)[0]
        for m in rng.choice(masks, size=5, replace=False):
            m = int(m)
            for kind, arr in [("AND", c_and), ("OR", c_or), ("XOR", c_xor)]:
                atom = dic.make_atom(kind, m)
                direct = float(np.dot(atom, r) / dic.m)
                assert abs(arr[m] - direct) < 1e-12


def test_proposition_1_disjoint_exact_recovery():
    """Verify exact support recovery for disjoint |S_l| >= 2 mixed AND/OR/XOR atoms."""
    dic = LogicalDictionary(n=10, d_max=4)
    true_atoms = [
        ("AND", (1 << 0) | (1 << 1)),
        ("OR", (1 << 2) | (1 << 3) | (1 << 4)),
        ("XOR", (1 << 5) | (1 << 6)),
        ("AND", (1 << 7) | (1 << 8) | (1 << 9)),
    ]
    weights = [1.5, -0.8, 0.4, -1.2]
    f = sum(w * dic.make_atom(k, m) for (k, m), w in zip(true_atoms, weights))

    res = run_omp(f, ("AND", "OR", "XOR"), dictionary=dic, k_max=6)
    recovered = {(res.gates[i], int(res.masks[i])) for i in range(4)}
    assert recovered == set(true_atoms)
    assert res.r2[3] > 1.0 - 1e-12


def test_spark_3_normalized_dependency():
    """Verify bar_phi^XOR_{0,1} = (sqrt(3)/2)(bar_phi^OR_{0,1} - bar_phi^AND_{0,1}) and eigenvalues {0, 4/3, 5/3}."""
    dic = LogicalDictionary(n=6, d_max=3)
    m = (1 << 0) | (1 << 1)
    a = dic.make_atom("AND", m)
    o = dic.make_atom("OR", m)
    x = dic.make_atom("XOR", m)
    assert np.max(np.abs(x - (np.sqrt(3.0) / 2.0) * (o - a))) < 1e-13

    Phi = np.column_stack([a, o, x])
    G = (Phi.T @ Phi) / dic.m
    eigs = np.sort(np.linalg.eigvalsh(G))
    assert np.allclose(eigs, [0.0, 4.0 / 3.0, 5.0 / 3.0], atol=1e-12)
