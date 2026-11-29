"""Task 4: MNIST Patch Masking — Seeded 3-Layer CNN (4x4 grid of 7x7 patches, n = 16).

Design:
  - Deterministic seed_everything(seed) for CNN initialization and dataloader shuffling.
  - Standard MNIST normalization (mean=0.1307, std=0.3081) applied after 0-masking raw pixels.
  - Balanced test selection: 2 correctly classified digits per class 0..9 (20 total).
  - Outputs both P(y* | x) and exact one-vs-rest log-odds.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import logits_to_prob_and_logodds, seed_everything

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "artifacts" / "data"
CACHE_DIR = ROOT / "artifacts" / "models" / "mnist_cnn"

_MEAN = 0.1307
_STD = 0.3081


class _MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _mask_patches_4x4(img_hw: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Apply (B, 16) masks to (28, 28) raw [0,1] image -> normalized (B, 1, 28, 28) float32."""
    b = len(masks)
    # Reshape masks (B, 4, 4) -> repeat 7x7 -> (B, 28, 28)
    grid = masks.reshape(b, 4, 4).repeat(7, axis=1).repeat(7, axis=2).astype(np.float32)
    masked = img_hw[None, :, :] * grid
    normed = (masked - _MEAN) / _STD
    return normed[:, None, :, :]


class MNISTCNNTask(AttributionTask):
    name = "mnist_cnn"
    display_name = "MNIST (CNN)"
    modality = "Image"
    model_name = "CNN"
    elements_desc = "4x4 patches (7x7 px)"
    primary_output = "prob"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 1024):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        model_path = CACHE_DIR / f"model_seed{self.seed}.pt"
        meta_path = CACHE_DIR / f"meta_seed{self.seed}.npz"

        if model_path.exists() and meta_path.exists():
            meta = np.load(meta_path)
            X_imgs = meta["X_imgs"]
            y_labels = meta["y_labels"]
            test_indices = meta["test_indices"]
            model = _MNISTCNN().to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            model.eval()
        else:
            import torchvision
            import torchvision.transforms as T

            print(f"[MNISTCNN] Downloading MNIST and training seeded CNN on {self.device} ...")
            tf = T.Compose([T.ToTensor(), T.Normalize((_MEAN,), (_STD,))])
            train_ds = torchvision.datasets.MNIST(DATA_DIR, train=True, download=True, transform=tf)
            test_ds = torchvision.datasets.MNIST(DATA_DIR, train=False, download=True, transform=tf)

            gen = torch.Generator().manual_seed(self.seed)
            train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True, generator=gen)

            seed_everything(self.seed)
            model = _MNISTCNN().to(self.device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            loss_fn = nn.CrossEntropyLoss()

            model.train()
            for _ in range(8):
                for xb, yb in train_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    opt.zero_grad()
                    loss_fn(model(xb), yb).backward()
                    opt.step()

            model.eval()
            test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512)
            all_preds = []
            with torch.inference_mode():
                for xb, _ in test_loader:
                    all_preds.append(model(xb.to(self.device)).argmax(dim=1).cpu().numpy())
            all_preds = np.concatenate(all_preds)
            all_targets = test_ds.targets.numpy()
            print(f"[MNISTCNN] Test accuracy: {(all_preds == all_targets).mean():.4f}")

            # Balanced selection: up to 3 correctly classified digits per class 0..9
            chosen = []
            for digit in range(10):
                cands = np.where((all_targets == digit) & (all_preds == digit))[0]
                chosen.extend(cands[:3].tolist())
            test_indices = np.array(chosen, dtype=np.int64)
            X_imgs = test_ds.data.numpy()[test_indices].astype(np.float32) / 255.0
            y_labels = all_targets[test_indices].astype(np.int64)

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
            np.savez(meta_path, X_imgs=X_imgs, y_labels=y_labels, test_indices=test_indices)

        # Interleave 2 per class (0..9, then 0..9) so n_instances=20 has exact 2 per digit
        order = []
        for rep in range(3):
            for digit in range(10):
                idx = digit * 3 + rep
                if idx < len(X_imgs):
                    order.append(idx)
        order = order[: self.n_instances]

        self.instances = []
        for out_idx, local_i in enumerate(order):
            img_hw = X_imgs[local_i].copy()
            lbl = int(y_labels[local_i])

            def make_eval(im: np.ndarray, label: int):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        x4d = _mask_patches_4x4(im, mb)
                        with torch.inference_mode():
                            z = model(torch.from_numpy(x4d).to(self.device)).cpu().numpy()
                        p, lo = logits_to_prob_and_logodds(z, label)
                        probs[s : s + len(mb)] = p
                        logodds[s : s + len(mb)] = lo
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(img_hw, lbl),
                    metadata={"test_index": int(test_indices[local_i]), "true_class": lbl},
                )
            )
