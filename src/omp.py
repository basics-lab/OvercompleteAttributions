"""Exact exhaustive Orthogonal Matching Pursuit (OMP) over logical dictionaries."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.dictionaries import LogicalDictionary


@dataclass
class OMPResult:
    """Full trajectory of k_max exact OMP steps on one value function."""

    r2: np.ndarray        # (k_max,) cumulative R^2(S_k)
    delta_r2: np.ndarray  # (k_max,) sequential marginal R^2(S_t) - R^2(S_{t-1})
    gates: list[str]      # length k_max, in {"LIN", "AND", "OR", "XOR", "NONE"}
    masks: np.ndarray     # (k_max,) uint32 bitmasks
    degrees: np.ndarray   # (k_max,) int32 subset sizes |S|


def run_omp(
    f_raw: np.ndarray,
    families: tuple[str, ...],
    dictionary: LogicalDictionary | None = None,
    n: int = 16,
    d_max: int = 5,
    k_max: int = 100,
) -> OMPResult:
    """Run exact exhaustive OMP over ``families`` on full truth table ``f_raw``."""
    dic = dictionary if dictionary is not None else LogicalDictionary(n=n, d_max=d_max)
    f = np.asarray(f_raw, dtype=np.float64)
    if f.shape != (dic.m,):
        raise ValueError(f"Expected f_raw of shape ({dic.m},), got {f.shape}")

    f = f - float(np.mean(f))
    f_energy = float(np.dot(f, f)) / dic.m
    if f_energy < 1e-18:
        return OMPResult(
            r2=np.ones(k_max, dtype=np.float64),
            delta_r2=np.zeros(k_max, dtype=np.float64),
            gates=["NONE"] * k_max,
            masks=np.zeros(k_max, dtype=np.uint32),
            degrees=np.zeros(k_max, dtype=np.int32),
        )

    # Exact top-k Walsh-Hadamard truncation on orthogonal XOR basis
    if families == ("XOR",):
        c = np.abs(dic.corr_xor(f))
        c[~dic.valid_dmax] = -1.0
        n_avail = int(np.sum(dic.valid_dmax))
        k_use = min(k_max, n_avail)
        top_idx = np.argpartition(c, -k_use)[-k_use:]
        top_idx = top_idx[np.argsort(c[top_idx])[::-1]]

        dr2 = np.zeros(k_max, dtype=np.float64)
        dr2[:k_use] = (c[top_idx] ** 2) / f_energy
        r2 = np.minimum(1.0, np.cumsum(dr2))
        gates = ["LIN" if dic.popcount[m] == 1 else "XOR" for m in top_idx]
        gates.extend(["NONE"] * (k_max - k_use))
        masks = np.zeros(k_max, dtype=np.uint32)
        masks[:k_use] = top_idx.astype(np.uint32)
        degs = np.zeros(k_max, dtype=np.int32)
        degs[:k_use] = dic.popcount[top_idx]
        return OMPResult(r2=r2, delta_r2=dr2, gates=gates, masks=masks, degrees=degs)

    r = f.copy()
    Q = np.empty((k_max, dic.m), dtype=np.float64)
    n_q = 0
    selected: set[tuple[str, int]] = set()

    max_steps = min(k_max, dic.n) if families == ("LIN",) else k_max
    r2_curve = np.zeros(k_max, dtype=np.float64)
    dr2_out = np.zeros(k_max, dtype=np.float64)
    gates_out: list[str] = []
    masks_out = np.zeros(k_max, dtype=np.uint32)
    degs_out = np.zeros(k_max, dtype=np.int32)

    r2_prev = 0.0
    for step in range(max_steps):
        best_val = -1.0
        best_kind = "NONE"
        best_mask = 0

        if families == ("LIN",):
            c = np.abs(dic.corr_and(r))
            c[~dic.valid_d1] = -1.0
            for _, m_sel in selected:
                c[m_sel] = -1.0
            m_best = int(np.argmax(c))
            best_val = float(c[m_best])
            best_kind = "LIN"
            best_mask = m_best
        else:
            for fam in families:
                if fam == "AND":
                    c = np.abs(dic.corr_and(r))
                elif fam == "OR":
                    c = np.abs(dic.corr_or(r))
                elif fam == "XOR":
                    c = np.abs(dic.corr_xor(r))
                else:
                    raise ValueError(f"Unknown family: {fam!r}")
                c[~dic.valid_dmax] = -1.0
                for k_sel, m_sel in selected:
                    if k_sel == "LIN" or k_sel == fam:
                        c[m_sel] = -1.0
                m_cand = int(np.argmax(c))
                v_cand = float(c[m_cand])
                if v_cand > best_val:
                    best_val = v_cand
                    best_mask = m_cand
                    best_kind = "LIN" if dic.popcount[m_cand] == 1 else fam

        if best_val <= 1e-14:
            r2_curve[step:] = r2_prev
            gates_out.extend(["NONE"] * (k_max - step))
            break

        selected.add((best_kind, best_mask))
        u = dic.make_atom(best_kind, best_mask)

        # Vectorized double Modified Gram-Schmidt under E[u*v] = dot(u, v) / 2^n
        if n_q > 0:
            Q_cur = Q[:n_q]
            for _ in range(2):
                coeffs = (Q_cur @ u) / dic.m
                u -= coeffs @ Q_cur
        u_norm = float(np.sqrt(np.dot(u, u) / dic.m))
        if u_norm < 1e-12:
            r2_now = r2_prev
        else:
            u /= u_norm
            Q[n_q] = u
            n_q += 1
            proj = float(np.dot(u, r)) / dic.m
            r -= proj * u
            r2_now = min(1.0, max(r2_prev, 1.0 - (float(np.dot(r, r)) / dic.m) / f_energy))

        r2_curve[step] = r2_now
        dr2_out[step] = r2_now - r2_prev
        gates_out.append(best_kind)
        masks_out[step] = np.uint32(best_mask)
        degs_out[step] = int(dic.popcount[best_mask])
        r2_prev = r2_now

    if len(gates_out) < k_max:
        r2_curve[len(gates_out) :] = r2_prev
        gates_out.extend(["NONE"] * (k_max - len(gates_out)))

    return OMPResult(
        r2=r2_curve,
        delta_r2=dr2_out,
        gates=gates_out,
        masks=masks_out,
        degrees=degs_out,
    )


def sequential_delta_r2_shares(
    gates: np.ndarray,
    delta_r2: np.ndarray,
    r2_k: np.ndarray,
    k: int = 25,
) -> np.ndarray:
    """Compute (n_instances, 4) sequential Delta-R^2 % shares for [LIN, AND, OR, XOR]."""
    n_inst = len(r2_k)
    shares = np.zeros((n_inst, 4), dtype=np.float64)
    g_codes = ("LIN", "AND", "OR", "XOR")
    for i in range(n_inst):
        denom = max(float(r2_k[i]), 1e-12)
        for g_i, gc in enumerate(g_codes):
            mask = gates[i, :k] == gc
            shares[i, g_i] = float(np.sum(delta_r2[i, :k][mask])) / denom * 100.0
    return shares
