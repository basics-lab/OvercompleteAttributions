"""Task 5: CIFAR-10 Patch Masking — Pretrained ResNet-20 (4x4 grid of 8x8 patches, n = 16).

Design:
  - Default masking uses 'dataset_mean' (0.0 in normalized ResNet input space);
    heavy Gaussian blur (sigma=4.0) is also supported.
  - Balanced selection: 2 correctly classified test images per class 0..9 (20 total).
  - Outputs both P(y* | x) and exact one-vs-rest log-odds.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import logits_to_prob_and_logodds, seed_everything

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "artifacts" / "data" / "cifar10"
CACHE_DIR = ROOT / "artifacts" / "models" / "cifar10_resnet20"

HUB_REPO = "chenyaofo/pytorch-cifar-models"
HUB_MODEL = "cifar10_resnet20"
_NORM_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
_NORM_STD = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


def _compute_fill_img(raw_chw: np.ndarray, masking: str, blur_sigma: float) -> np.ndarray:
    if masking == "dataset_mean":
        return np.broadcast_to(_NORM_MEAN[:, None, None], raw_chw.shape).copy()
    if masking == "blur":
        from scipy.ndimage import gaussian_filter

        return np.stack([gaussian_filter(raw_chw[c], sigma=blur_sigma) for c in range(3)]).astype(np.float32)
    raise ValueError(f"Unsupported masking={masking!r}; choose 'dataset_mean' or 'blur'")


class CIFAR10ResNetTask(AttributionTask):
    name = "cifar10_resnet20"
    display_name = "CIFAR-10 (ResNet-20)"
    modality = "Image"
    model_name = "ResNet-20"
    elements_desc = "4x4 patches (8x8 px)"
    primary_output = "prob"

    def __init__(
        self,
        n_instances: int = 20,
        seed: int = 42,
        device: str = "cpu",
        masking: str = "dataset_mean",
        blur_sigma: float = 4.0,
        batch_size: int = 1024,
    ):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.masking = masking
        self.blur_sigma = blur_sigma
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        import torchvision
        import torchvision.transforms as T

        print(f"[CIFAR10ResNet20] Loading {HUB_REPO}:{HUB_MODEL} on {self.device} ...")
        model = torch.hub.load(HUB_REPO, HUB_MODEL, pretrained=True, verbose=False, trust_repo=True).to(self.device)
        model.eval()

        meta_path = CACHE_DIR / f"meta_seed{self.seed}.npz"
        if meta_path.exists():
            meta = np.load(meta_path)
            X_imgs = meta["X_imgs"]
            y_labels = meta["y_labels"]
            test_indices = meta["test_indices"]
        else:
            tf = T.Compose([T.ToTensor(), T.Normalize(_NORM_MEAN.tolist(), _NORM_STD.tolist())])
            test_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=tf)
            loader = torch.utils.data.DataLoader(test_ds, batch_size=256, num_workers=0)
            all_preds = []
            with torch.inference_mode():
                for xb, _ in loader:
                    all_preds.append(model(xb.to(self.device)).argmax(dim=1).cpu().numpy())
            all_preds = np.concatenate(all_preds)
            all_targets = np.array(test_ds.targets, dtype=np.int64)
            print(f"[CIFAR10ResNet20] Test accuracy: {(all_preds == all_targets).mean():.4f}")

            raw_ds = torchvision.datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=T.ToTensor())
            chosen = []
            for cls in range(10):
                cands = np.where((all_targets == cls) & (all_preds == cls))[0]
                chosen.extend(cands[:3].tolist())
            test_indices = np.array(chosen, dtype=np.int64)
            X_imgs = np.stack([raw_ds[int(i)][0].numpy() for i in test_indices]).astype(np.float32)
            y_labels = all_targets[test_indices]

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(meta_path, X_imgs=X_imgs, y_labels=y_labels, test_indices=test_indices)

        order = []
        for rep in range(3):
            for cls in range(10):
                idx = cls * 3 + rep
                if idx < len(X_imgs):
                    order.append(idx)
        order = order[: self.n_instances]

        nm = _NORM_MEAN[:, None, None]
        ns = _NORM_STD[:, None, None]
        use_amp = self.device in ("cuda", "mps")

        self.instances = []
        for out_idx, local_i in enumerate(order):
            raw_chw = X_imgs[local_i].copy()
            lbl = int(y_labels[local_i])
            fill_chw = _compute_fill_img(raw_chw, self.masking, self.blur_sigma)
            # Pre-normalize both raw and fill images once!
            raw_norm = (raw_chw - nm) / ns
            fill_norm = (fill_chw - nm) / ns

            def make_eval(rn: np.ndarray, fn: np.ndarray, label: int):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        # (B, 1, 32, 32) binary spatial mask
                        grid = mb.reshape(len(mb), 4, 4).repeat(8, axis=1).repeat(8, axis=2)[:, None, :, :].astype(np.float32)
                        imgs = grid * rn[None, :, :, :] + (1.0 - grid) * fn[None, :, :, :]
                        x_t = torch.from_numpy(imgs).to(self.device)
                        with torch.inference_mode():
                            if use_amp:
                                with torch.autocast(device_type=self.device, dtype=torch.float16):
                                    z = model(x_t).float().cpu().numpy()
                            else:
                                z = model(x_t).cpu().numpy()
                        p, lo = logits_to_prob_and_logodds(z, label)
                        probs[s : s + len(mb)] = p
                        logodds[s : s + len(mb)] = lo
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(raw_norm, fill_norm, lbl),
                    metadata={
                        "test_index": int(test_indices[local_i]),
                        "true_class": lbl,
                        "masking": self.masking,
                    },
                )
            )
