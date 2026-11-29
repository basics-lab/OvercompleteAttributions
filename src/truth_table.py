"""Canonical truth-table, device, and seeding utilities.

All tasks and dictionaries across this repository use ONE canonical bit ordering:
LSB-first, so row ``idx`` in ``0 .. 2^n - 1`` has feature ``i`` equal to
``(idx >> i) & 1``.
"""

from __future__ import annotations

import os
import random
import numpy as np


def make_truth_table(n: int = 16) -> np.ndarray:
    """Return canonical (2^n, n) uint8 binary truth table (LSB-first)."""
    idx = np.arange(1 << n, dtype=np.uint32)
    bits = ((idx[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype(np.uint8)
    return bits


def popcount_table(n: int = 16) -> np.ndarray:
    """Return (2^n,) int32 array of Hamming weights for masks 0 .. 2^n - 1."""
    idx = np.arange(1 << n, dtype=np.uint32)
    pc = np.zeros(1 << n, dtype=np.int32)
    for b in range(n):
        pc += ((idx >> b) & 1).astype(np.int32)
    return pc


def seed_everything(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(preferred: str | None = None) -> str:
    """Return best available PyTorch device ('cuda' > 'mps' > 'cpu')."""
    if preferred is not None:
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def logits_to_prob_and_logodds(logits: np.ndarray, target_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert (N, C) logits to target probability and exact one-vs-rest log-odds.

    log-odds = z_{y*} - logsumexp_{c != y*} z_c = log(P(y*) / (1 - P(y*))).
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError(f"Expected 2D logits with >=2 classes, got shape {logits.shape}")
    max_z = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_z
    exp_z = np.exp(shifted)
    sum_all = np.sum(exp_z, axis=1)
    prob = exp_z[:, target_idx] / sum_all

    # Stable logsumexp over all classes except target_idx
    other_cols = [c for c in range(logits.shape[1]) if c != target_idx]
    other_logits = logits[:, other_cols]
    other_max = np.max(other_logits, axis=1)
    lse_other = other_max + np.log(np.sum(np.exp(other_logits - other_max[:, None]), axis=1))
    logodds = logits[:, target_idx] - lse_other
    return prob.astype(np.float32), logodds.astype(np.float32)


def probs_to_logodds(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert target probabilities in [0, 1] to clipped log-odds log(p / (1 - p))."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p)).astype(np.float32)
