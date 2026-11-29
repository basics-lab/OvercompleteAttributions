"""Base abstractions for exact n=16 attribution tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable
import numpy as np


@dataclass
class TaskInstance:
    """One attribution instance over n binary features.

    ``evaluate_fn(X)`` takes a (B, n) binary array (canonical LSB-first order)
    and returns a dict of float32 1D arrays of length B:
      - classifiers: {"prob": P(y*|x), "logit": log(P(y*)/(1 - P(y*)))}
      - regression / similarity (e.g. CLIP): {"score": sim(x)}
    """

    name: str
    n: int
    evaluate_fn: Callable[[np.ndarray], dict[str, np.ndarray]]
    metadata: dict = field(default_factory=dict)


class AttributionTask(ABC):
    """Abstract base class for reproducible n=16 attribution tasks."""

    name: str = ""
    display_name: str = ""
    modality: str = ""
    model_name: str = ""
    elements_desc: str = ""
    primary_output: str = "prob"  # "prob", "logit", or "score"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu"):
        self.n_instances = n_instances
        self.seed = seed
        self.device = device
        self.instances: list[TaskInstance] = []

    @abstractmethod
    def load(self) -> None:
        """Load or train the deterministic model and populate ``self.instances``."""
        raise NotImplementedError
