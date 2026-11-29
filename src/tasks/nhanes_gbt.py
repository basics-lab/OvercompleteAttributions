"""Task 3: CDC NHANES 2017-2018 Diabetes — HistGBT (n = 16 features).

Design:
  - NHANES sentinel missingness codes {7, 9, 77, 99, ...} are applied only to
    questionnaire/categorical columns, preserving continuous lab/body values.
  - Stratified 70 / 15 / 15 train / val / test split; top-16 features selected
    via validation permutation importance with empirical-mean ablation.
  - Outputs both P(diabetic | x) and exact decision_function log-odds.
"""

from __future__ import annotations

from pathlib import Path
import urllib.request
import joblib
import numpy as np

from src.tasks.base import AttributionTask, TaskInstance
from src.truth_table import seed_everything

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "artifacts" / "data" / "nhanes"
CACHE_DIR = ROOT / "artifacts" / "models" / "nhanes_gbt"
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"

_NHANES_FILES = [
    ("DEMO_J.XPT", ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "DMDMARTL", "INDFMPIR", "DMDHHSIZ"]),
    ("BMX_J.XPT", ["BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "BMXHIP", "BMXARMC", "BMXTHICR"]),
    ("BPX_J.XPT", ["BPXSY1", "BPXDI1", "BPXSY2", "BPXDI2", "BPXSY3", "BPXDI3", "BPXPLS"]),
    ("GHB_J.XPT", ["LBXGH"]),
    ("GLU_J.XPT", ["LBXGLU"]),
    ("INS_J.XPT", ["LBXIN"]),
    ("TCHOL_J.XPT", ["LBXTC"]),
    ("HDL_J.XPT", ["LBDHDD"]),
    ("TRIGLY_J.XPT", ["LBXTR", "LBDLDL"]),
    ("BIOPRO_J.XPT", ["LBXSBU", "LBXSCR", "LBXSUA", "LBXSCA", "LBXSPH", "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSTB", "LBXSTP", "LBXSAL", "LBXSGTSI"]),
    ("CBC_J.XPT", ["LBXWBCSI", "LBXRBCSI", "LBXHGB", "LBXHCT", "LBXPLTSI"]),
    ("ALB_CR_J.XPT", ["URXUMA", "URXUCR"]),
    ("FERTIN_J.XPT", ["LBXFER"]),
    ("VID_J.XPT", ["LBXVIDMS"]),
    ("BPQ_J.XPT", ["BPQ020", "BPQ080"]),
    ("SMQ_J.XPT", ["SMQ020", "SMQ040"]),
    ("ALQ_J.XPT", ["ALQ111", "ALQ121"]),
    ("PAQ_J.XPT", ["PAQ605", "PAQ620", "PAQ650", "PAQ665"]),
    ("MCQ_J.XPT", ["MCQ010", "MCQ080", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F"]),
]
_TARGET_FILE = "DIQ_J.XPT"
_TARGET_COL = "DIQ010"

# ONLY these questionnaire/categorical columns use 7/9/77/99 refusal/DK sentinel codes!
_CATEGORICAL_SENTINEL_COLS = {
    "DMDEDUC2", "DMDMARTL",
    "BPQ020", "BPQ080",
    "SMQ020", "SMQ040",
    "ALQ111", "ALQ121",
    "PAQ605", "PAQ620", "PAQ650", "PAQ665",
    "MCQ010", "MCQ080", "MCQ160B", "MCQ160C", "MCQ160E", "MCQ160F",
}


def _download_xpt(filename: str, cols: list[str]):
    import pandas as pd

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / filename
    if not path.exists():
        url = f"{BASE_URL}/{filename}"
        urllib.request.urlretrieve(url, path)
    df = pd.read_sas(path, format="xport")
    keep = ["SEQN"] + [c for c in cols if c in df.columns]
    return df[keep]


def _load_nhanes():
    dfs = [_download_xpt(fname, cols) for fname, cols in _NHANES_FILES]
    merged = dfs[0]
    for df in dfs[1:]:
        merged = merged.merge(df, on="SEQN", how="left")
    tgt = _download_xpt(_TARGET_FILE, [_TARGET_COL])
    merged = merged.merge(tgt, on="SEQN", how="inner")
    merged = merged[merged[_TARGET_COL].isin([1.0, 2.0])].copy()
    y = (merged[_TARGET_COL] == 1.0).astype(np.int64).values

    feat_df = merged.drop(columns=["SEQN", _TARGET_COL])
    # Fix: ONLY replace sentinel codes on questionnaire/categorical columns!
    sentinels = {7, 9, 77, 99, 777, 999, 7777, 9999}
    for col in feat_df.columns:
        if col in _CATEGORICAL_SENTINEL_COLS:
            feat_df[col] = feat_df[col].where(~feat_df[col].isin(sentinels))

    feat_df = feat_df.dropna(axis=1, thresh=int(0.5 * len(feat_df)))
    return feat_df.values.astype(np.float32), y, list(feat_df.columns)


class NHANESGBTTask(AttributionTask):
    name = "nhanes_gbt"
    display_name = "NHANES (HistGBT)"
    modality = "Tabular"
    model_name = "HistGBT"
    elements_desc = "Top-16 clinical feats"
    primary_output = "prob"

    def __init__(self, n_instances: int = 20, seed: int = 42, device: str = "cpu", batch_size: int = 8192):
        super().__init__(n_instances=n_instances, seed=seed, device="cpu")
        self.batch_size = batch_size

    def load(self) -> None:
        seed_everything(self.seed)
        model_path = CACHE_DIR / f"model_seed{self.seed}.pkl"
        meta_path = CACHE_DIR / f"meta_seed{self.seed}.npz"
        feat_path = CACHE_DIR / f"features_seed{self.seed}.txt"

        if model_path.exists() and meta_path.exists() and feat_path.exists():
            model = joblib.load(model_path)
            meta = np.load(meta_path)
            X_test_i = meta["X_test_i"]
            y_test = meta["y_test"]
            train_mean = meta["train_mean"]
            top16 = meta["top16"]
            chosen = meta["chosen"]
            feature_names = feat_path.read_text().splitlines()
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            from sklearn.impute import SimpleImputer
            from sklearn.inspection import permutation_importance
            from sklearn.metrics import roc_auc_score
            from sklearn.model_selection import train_test_split

            print("[NHANESGBT] Loading CDC NHANES 2017-2018 & training HistGBT ...")
            X_raw, y, feature_names = _load_nhanes()

            X_train, X_temp, y_train, y_temp = train_test_split(
                X_raw, y, test_size=0.30, random_state=self.seed, stratify=y
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.50, random_state=self.seed, stratify=y_temp
            )

            imputer = SimpleImputer(strategy="mean")
            X_train_i = imputer.fit_transform(X_train).astype(np.float32)
            X_val_i = imputer.transform(X_val).astype(np.float32)
            X_test_i = imputer.transform(X_test).astype(np.float32)
            train_mean = X_train_i.mean(axis=0).astype(np.float32)

            model = HistGradientBoostingClassifier(
                max_iter=300, max_depth=6, learning_rate=0.05, random_state=self.seed
            )
            model.fit(X_train_i, y_train)
            auc = roc_auc_score(y_test, model.predict_proba(X_test_i)[:, 1])
            print(f"[NHANESGBT] Test ROC-AUC: {auc:.4f}")

            # Select top-16 strictly on validation split (zero test leakage)
            perm = permutation_importance(model, X_val_i, y_val, n_repeats=5, random_state=self.seed)
            top16 = np.sort(np.argsort(perm.importances_mean)[::-1][:16])

            # Balanced deterministic test selection: diabetic + moderate/borderline-to-low non-diabetic
            # (avoid picking only extreme P<0.001 patients whose truth table is near-constant)
            test_probs = model.predict_proba(X_test_i)[:, 1]
            rng = np.random.default_rng(self.seed)
            pos_cands = np.where((y_test == 1) & (test_probs >= 0.25))[0]
            neg_cands = np.where((y_test == 0) & (test_probs >= 0.05) & (test_probs <= 0.60))[0]
            rng.shuffle(pos_cands)
            rng.shuffle(neg_cands)
            chosen = np.array(pos_cands[:15].tolist() + neg_cands[:15].tolist(), dtype=np.int64)

            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, model_path)
            np.savez(
                meta_path,
                X_test_i=X_test_i,
                y_test=y_test,
                train_mean=train_mean,
                top16=top16,
                chosen=chosen,
            )
            feat_path.write_text("\n".join(feature_names))

        # Interleave pos and neg so even n_instances=1 starts with a diabetic instance
        pos_all = [int(i) for i in chosen if y_test[i] == 1]
        neg_all = [int(i) for i in chosen if y_test[i] == 0]
        final_idx = []
        for k in range(max(len(pos_all), len(neg_all))):
            if k < len(pos_all):
                final_idx.append(pos_all[k])
            if k < len(neg_all):
                final_idx.append(neg_all[k])
        final_idx = final_idx[: self.n_instances]

        self.instances = []
        for out_idx, test_i in enumerate(final_idx):
            pt = X_test_i[test_i].astype(np.float32).copy()
            lbl = int(y_test[test_i])

            def make_eval(point: np.ndarray, fidx: np.ndarray, tm: np.ndarray):
                def evaluate_fn(masks: np.ndarray) -> dict[str, np.ndarray]:
                    masks = np.asarray(masks, dtype=np.uint8)
                    n_rows = len(masks)
                    probs = np.empty(n_rows, dtype=np.float32)
                    logodds = np.empty(n_rows, dtype=np.float32)
                    for s in range(0, n_rows, self.batch_size):
                        mb = masks[s : s + self.batch_size]
                        feats = np.tile(tm, (len(mb), 1))
                        feats[:, fidx] = np.where(mb == 1, point[fidx][None, :], tm[fidx][None, :])
                        probs[s : s + len(mb)] = model.predict_proba(feats)[:, 1].astype(np.float32)
                        logodds[s : s + len(mb)] = model.decision_function(feats).astype(np.float32)
                    return {"prob": probs, "logit": logodds}

                return evaluate_fn

            self.instances.append(
                TaskInstance(
                    name=f"{self.name}_{out_idx:03d}",
                    n=16,
                    evaluate_fn=make_eval(pt, top16, train_mean),
                    metadata={
                        "test_index": int(test_i),
                        "true_label": lbl,
                        "feature_indices": top16.tolist(),
                        "feature_names": [feature_names[j] for j in top16],
                    },
                )
            )
