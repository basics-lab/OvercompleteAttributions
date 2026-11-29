"""Task 1: Breast Cancer Wisconsin — TabPFN v3.5 (n = 16 features).

Reproducible design & fixes:
  - Stratified 70 / 15 / 15 train / val / test split (seed=42).
  - Top-16 features selected strictly on train/val (zero test leakage).
  - TabPFN v3.5 classifier (fit_mode='fit_with_cache' for fast 2^16 scoring).
  - Native NaN missingness masking (with optional 'mean' baseline).
  - Outputs both P(malignant | x) and exact log-odds log(P / (1 - P)).
"""

from __future__ import annotations

import os
import numpy as np

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import probs_to_logodds, seed_everything


class BreastCancerTabPFNTask(AttributionTask):
    name = "breast_cancer_tabpfn"
    display_name = "Breast Cancer (TabPFN)"
    modality = "Tabular"
    model_name = "TabPFN v3.5"
    elements_desc = "Top-16 features"
    primary_output = "prob"

    def __init__(
        self,
        n_instances: int = 20,
        seed: int = 42,
        device: str = "cpu",
        masking: str = "nan",
        n_estimators: int = 4,
        batch_size: int = 4096,
    ):
        super().__init__(n_instances=n_instances, seed=seed, device=device)
        if masking not in ("nan", "mean"):
            raise ValueError("masking must be 'nan' or 'mean'")
        self.masking = masking
        self.n_estimators = n_estimators
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        if self.device == "mps":
            os.environ.setdefault("TABPFN_MPS_MEMORY_FRACTION", "0.7")

        from sklearn.datasets import load_breast_cancer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split

        data = load_breast_cancer()
        X, y = data.data.astype(np.float32), data.target.astype(np.int64)  # 0=malignant, 1=benign
        feat_names = list(data.feature_names)

        # Stratified 70 / 15 / 15 split
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, random_state=self.seed, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, random_state=self.seed, stratify=y_temp
        )

        # Select top-16 features strictly on train/val (no test leakage)
        selector = RandomForestClassifier(n_estimators=200, random_state=self.seed, n_jobs=-1)
        selector.fit(X_train, y_train)
        perm = permutation_importance(selector, X_val, y_val, n_repeats=10, random_state=self.seed)
        top16 = np.sort(np.argsort(perm.importances_mean)[::-1][:16])
        train_mean = X_train[:, top16].mean(axis=0).astype(np.float32)

        # Fit TabPFN v3.5 on the 16 selected features (clean, self-contained, fast)
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        clf_kwargs = dict(
            device=self.device,
            n_estimators=self.n_estimators,
            random_state=self.seed,
            fit_mode="fit_with_cache",
        )
        clf = TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, **clf_kwargs)

        clf.fit(X_train[:, top16], y_train)
        test_probs = clf.predict_proba(X_test[:, top16])
        test_preds = np.argmax(test_probs, axis=1)
        acc = float((test_preds == y_test).mean())
        print(f"[BreastCancerTabPFN] Test accuracy (16 feats): {acc:.4f} (device={self.device})")

        # Select balanced 10 malignant + 10 benign test instances (correctly classified first)
        n_pos = self.n_instances // 2
        n_neg = self.n_instances - n_pos
        idx_c0 = [i for i in range(len(y_test)) if y_test[i] == 0 and test_preds[i] == 0]
        idx_c1 = [i for i in range(len(y_test)) if y_test[i] == 1 and test_preds[i] == 1]
        chosen = idx_c0[:n_pos] + idx_c1[:n_neg]
        if len(chosen) < self.n_instances:
            rem = [i for i in range(len(y_test)) if i not in chosen]
            chosen.extend(rem[: self.n_instances - len(chosen)])

        self.instances = []
        fill_vec = np.full(16, np.nan, dtype=np.float32) if self.masking == "nan" else train_mean

        for out_idx, test_i in enumerate(chosen):
            pt = X_test[test_i, top16].astype(np.float32).copy()
            true_lbl = int(y_test[test_i])

            def make_eval(point: np.ndarray, baseline: np.ndarray):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs_out = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        X_in = np.where(mb == 1, point[None, :], baseline[None, :]).astype(np.float32)
                        p = clf.predict_proba(X_in)[:, 0]  # P(malignant)
                        probs_out[s : s + len(mb)] = p.astype(np.float32)
                    logits_out = probs_to_logodds(probs_out)
                    return {"prob": probs_out, "logit": logits_out}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(pt, fill_vec),
                    metadata={
                        "test_index": int(test_i),
                        "true_label": true_lbl,
                        "target_class": 0,
                        "masking": self.masking,
                        "feature_indices": top16.tolist(),
                        "feature_names": [feat_names[j] for j in top16],
                    },
                )
            )
