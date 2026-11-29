"""Task 2: Forest CoverType — Seeded PyTorch MLP (n = 16 features).

Reproducible design & fixes:
  - Deterministic stratified train / val / test subsample from sklearn fetch_covtype.
  - Seeded PyTorch MLP (54 -> 256 -> 128 -> 7) cached deterministically.
  - Top-16 features selected via validation permutation importance (zero test leakage).
  - Masked features replaced with training-set mean (0.0 in standardized space).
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
CACHE_DIR = ROOT / "artifacts" / "models" / "covtype_mlp"


class _CovtypeMLP(nn.Module):
    def __init__(self, n_in: int = 54, n_classes: int = 7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CovtypeMLPTask(AttributionTask):
    name = "covtype_mlp"
    display_name = "Covtype (MLP)"
    modality = "Tabular"
    model_name = "MLP"
    elements_desc = "Top-16 covariates"
    primary_output = "prob"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 4096):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        model_path = CACHE_DIR / f"model_seed{self.seed}.pt"
        meta_path = CACHE_DIR / f"meta_seed{self.seed}.npz"

        if model_path.exists() and meta_path.exists():
            meta = np.load(meta_path)
            X_test_s = meta["X_test_s"]
            y_test = meta["y_test"]
            train_mean = meta["train_mean"]
            top16 = meta["top16"]
            chosen = meta["chosen"]
            model = _CovtypeMLP(X_test_s.shape[1], 7).to(self.device)
            model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
            model.eval()
        else:
            from sklearn.datasets import fetch_covtype
            from sklearn.model_selection import train_test_split
            from sklearn.preprocessing import StandardScaler

            print("[CovtypeMLP] Loading fetch_covtype and training seeded MLP ...")
            data = fetch_covtype()
            X_all = data.data.astype(np.float32)
            y_all = (data.target - 1).astype(np.int64)  # 0..6

            # Stratified 60k subsample -> 45k train / 7.5k val / 7.5k test
            X_sub, _, y_sub, _ = train_test_split(
                X_all, y_all, train_size=60000, random_state=self.seed, stratify=y_all
            )
            X_train, X_temp, y_train, y_temp = train_test_split(
                X_sub, y_sub, test_size=0.25, random_state=self.seed, stratify=y_sub
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.50, random_state=self.seed, stratify=y_temp
            )

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train).astype(np.float32)
            X_val_s = scaler.transform(X_val).astype(np.float32)
            X_test_s = scaler.transform(X_test).astype(np.float32)
            train_mean = X_train_s.mean(axis=0).astype(np.float32)

            seed_everything(self.seed)
            model = _CovtypeMLP(X_train_s.shape[1], 7).to(self.device)
            opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = nn.CrossEntropyLoss()

            ds = torch.utils.data.TensorDataset(torch.from_numpy(X_train_s), torch.from_numpy(y_train))
            gen = torch.Generator().manual_seed(self.seed)
            loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=True, generator=gen)

            model.train()
            for _ in range(20):
                for xb, yb in loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    opt.zero_grad()
                    loss_fn(model(xb), yb).backward()
                    opt.step()

            model.eval()
            with torch.inference_mode():
                val_logits = model(torch.from_numpy(X_val_s).to(self.device)).cpu().numpy()
                test_logits = model(torch.from_numpy(X_test_s).to(self.device)).cpu().numpy()
            test_preds = test_logits.argmax(axis=1)
            print(f"[CovtypeMLP] Test accuracy: {(test_preds == y_test).mean():.4f}")

            # Select top-16 features via validation permutation drop (zero test leakage)
            rng = np.random.default_rng(self.seed)
            base_acc = (val_logits.argmax(axis=1) == y_val).mean()
            imps = np.zeros(X_val_s.shape[1], dtype=np.float64)
            for j in range(X_val_s.shape[1]):
                Xv = X_val_s.copy()
                Xv[:, j] = rng.permutation(Xv[:, j])
                with torch.inference_mode():
                    pl = model(torch.from_numpy(Xv).to(self.device)).argmax(dim=1).cpu().numpy()
                imps[j] = base_acc - (pl == y_val).mean()
            top16 = np.sort(np.argsort(imps)[::-1][:16])

            # Balanced test selection across classes (correctly classified)
            chosen_list = []
            for cls in range(7):
                cands = [i for i in range(len(y_test)) if y_test[i] == cls and test_preds[i] == cls]
                chosen_list.extend(cands[:3])
            chosen = np.array(chosen_list[: max(self.n_instances, 30)], dtype=np.int64)

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), model_path)
            np.savez(
                meta_path,
                X_test_s=X_test_s,
                y_test=y_test,
                train_mean=train_mean,
                top16=top16,
                chosen=chosen,
            )

        self.instances = []
        for out_idx, test_i in enumerate(chosen[: self.n_instances]):
            pt = X_test_s[test_i].astype(np.float32).copy()
            lbl = int(y_test[test_i])

            def make_eval(point: np.ndarray, label: int, fidx: np.ndarray, tm: np.ndarray):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        feats = np.tile(tm, (len(mb), 1))
                        feats[:, fidx] = np.where(mb == 1, point[fidx][None, :], tm[fidx][None, :])
                        with torch.inference_mode():
                            z = model(torch.from_numpy(feats).to(self.device)).cpu().numpy()
                        p, lo = logits_to_prob_and_logodds(z, label)
                        probs[s : s + len(mb)] = p
                        logodds[s : s + len(mb)] = lo
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(pt, lbl, top16, train_mean),
                    metadata={
                        "test_index": int(test_i),
                        "true_class": lbl,
                        "feature_indices": top16.tolist(),
                    },
                )
            )
