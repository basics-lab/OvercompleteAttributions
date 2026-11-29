"""Registry of all 8 reproducible n = 16 attribution benchmark tasks."""

from __future__ import annotations

from src.tasks.base import AttributionTask

TASK_ORDER: list[str] = [
    "breast_cancer_tabpfn",
    "covtype_mlp",
    "nhanes_gbt",
    "mnist_cnn",
    "cifar10_resnet20",
    "sentiment_distilbert",
    "flickr_clip",
    "vqav2_vilt",
]


def build_task(name: str, n_instances: int = 20, seed: int = 42, device: str = "cpu") -> AttributionTask:
    if name == "breast_cancer_tabpfn":
        from src.tasks.breast_cancer_tabpfn import BreastCancerTabPFNTask

        return BreastCancerTabPFNTask(n_instances=n_instances, seed=seed, device=device)
    if name == "covtype_mlp":
        from src.tasks.covtype_mlp import CovtypeMLPTask

        return CovtypeMLPTask(n_instances=n_instances, seed=seed, device=device)
    if name == "nhanes_gbt":
        from src.tasks.nhanes_gbt import NHANESGBTTask

        return NHANESGBTTask(n_instances=n_instances, seed=seed, device="cpu")
    if name == "mnist_cnn":
        from src.tasks.mnist_cnn import MNISTCNNTask

        return MNISTCNNTask(n_instances=n_instances, seed=seed, device=device)
    if name == "cifar10_resnet20":
        from src.tasks.cifar10_resnet import CIFAR10ResNetTask

        return CIFAR10ResNetTask(n_instances=n_instances, seed=seed, device=device)
    if name == "sentiment_distilbert":
        from src.tasks.sentiment_distilbert import SentimentDistilBERTTask

        return SentimentDistilBERTTask(n_instances=n_instances, seed=seed, device=device)
    if name == "flickr_clip":
        from src.tasks.flickr_clip import FlickrCLIPTask

        return FlickrCLIPTask(n_instances=n_instances, seed=seed, device=device)
    if name == "vqav2_vilt":
        from src.tasks.vqav2_vilt import VQAv2ViLTTask

        return VQAv2ViLTTask(n_instances=n_instances, seed=seed, device=device)
    raise ValueError(f"Unknown task {name!r}; expected one of {TASK_ORDER}")
