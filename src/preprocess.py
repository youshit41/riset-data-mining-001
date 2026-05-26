"""
Preprocessing pipeline untuk dataset Sleep Health & Lifestyle.

Perbaikan dari versi notebook awal:
1. Kelas minoritas 4 & 5 digabung jadi "Low" -> total 5 kelas (Low, 6, 7, 8, 9).
   Alasan: kelas 4 (n=5) dan 5 (n=7) terlalu kecil untuk dipelajari secara terpisah;
   setelah split 70/15/15 hanya tersisa 1 sampel per kelas di val/test -> metrik tidak reliable.
2. Diastolic di-drop. Korelasi Systolic-Diastolic >0.9 (multikolinearitas);
   Systolic dipertahankan karena |korelasinya| dengan target sedikit lebih kuat (-0.12 vs -0.11).
3. Held-out test 15% + Stratified 5-Fold CV pada sisanya, bukan single train/val split.
   Setiap fold punya scaler & encoder sendiri (fit on its own train) untuk mencegah leakage.
4. Random seed di-set untuk python.random, numpy, dan torch.

Output:
    data/processed/
        test.pt                                 # held-out test (final reporting only)
        fold_<k>/train.pt, val.pt               # k = 0..4
        fold_<k>/num_scaler.joblib              # per-fold scaler
        fold_<k>/cat_encoder.joblib             # per-fold encoder
        fold_<k>/class_weights.pt               # per-fold class weights
        _metadata.json                          # skema global + cardinalities
"""
from __future__ import annotations

import json
import random
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 0.15

NUM_FEATURES = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
    "Systolic",
]
CAT_FEATURES = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]
TARGET = "Quality of Sleep"

# Class merge: 4 & 5 -> "Low" (index 0). 6,7,8,9 -> indices 1..4.
TARGET_MAP = {4: 0, 5: 0, 6: 1, 7: 2, 8: 3, 9: 4}
TARGET_INVERSE = {0: "Low (4-5)", 1: "6", 2: "7", 3: "8", 4: "9"}
N_CLASSES = 5


def set_seeds(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_raw(raw_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    # ASUMSI DOMAIN: NaN pada Sleep Disorder = pasien tidak melaporkan/menderita gangguan.
    # Berdasarkan struktur survei dataset asli (dari Kaggle), kolom hanya diisi jika ada diagnosis.
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")
    # Blood Pressure "sys/dia" -> dua kolom int. Diastolic akan di-drop di bawah.
    df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    # Normalisasi label BMI: "Normal Weight" dan "Normal" semantically identical.
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    df = df.drop(columns=["Person ID", "Blood Pressure", "Diastolic"])
    assert df.isna().sum().sum() == 0, "Masih ada missing values setelah cleaning"
    return df


def remap_target(df: pd.DataFrame) -> np.ndarray:
    return df[TARGET].map(TARGET_MAP).astype(np.int64).to_numpy()


def fit_preprocessors(
    X_train: pd.DataFrame,
) -> tuple[StandardScaler, OrdinalEncoder]:
    num_scaler = StandardScaler().fit(X_train[NUM_FEATURES])
    cat_encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.int64,
    ).fit(X_train[CAT_FEATURES])
    return num_scaler, cat_encoder


def transform(
    X: pd.DataFrame,
    num_scaler: StandardScaler,
    cat_encoder: OrdinalEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    return (
        num_scaler.transform(X[NUM_FEATURES]).astype(np.float32),
        cat_encoder.transform(X[CAT_FEATURES]),
    )


def to_bundle(x_num: np.ndarray, x_cat: np.ndarray, y: np.ndarray) -> dict:
    return {
        "x_num": torch.tensor(x_num, dtype=torch.float32),
        "x_cat": torch.tensor(x_cat, dtype=torch.long),
        "y": torch.tensor(y, dtype=torch.long),
    }


def compute_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = Counter(y.tolist())
    total = sum(counts.values())
    w = np.array([total / (n_classes * counts.get(i, 1)) for i in range(n_classes)])
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def write_fold(
    fold_dir: Path,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
) -> dict:
    fold_dir.mkdir(parents=True, exist_ok=True)
    num_scaler, cat_encoder = fit_preprocessors(X_tr)

    Xn_tr, Xc_tr = transform(X_tr, num_scaler, cat_encoder)
    Xn_va, Xc_va = transform(X_va, num_scaler, cat_encoder)

    torch.save(to_bundle(Xn_tr, Xc_tr, y_tr), fold_dir / "train.pt")
    torch.save(to_bundle(Xn_va, Xc_va, y_va), fold_dir / "val.pt")
    joblib.dump(num_scaler, fold_dir / "num_scaler.joblib")
    joblib.dump(cat_encoder, fold_dir / "cat_encoder.joblib")
    torch.save(compute_class_weights(y_tr, N_CLASSES), fold_dir / "class_weights.pt")

    return {
        "train": int(len(y_tr)),
        "val": int(len(y_va)),
        "train_class_dist": dict(sorted(Counter(y_tr.tolist()).items())),
        "val_class_dist": dict(sorted(Counter(y_va.tolist()).items())),
        "cat_cardinalities": [int(len(c)) for c in cat_encoder.categories_],
    }


def run(project_root: Path) -> dict:
    set_seeds()
    raw_csv = project_root / "data" / "raw" / "Sleep_health_and_lifestyle_dataset.csv"
    proc_dir = project_root / "data" / "processed"
    if proc_dir.exists():
        # Bersihkan output lama supaya tidak campur dengan format split lama
        for p in proc_dir.iterdir():
            if p.is_file():
                p.unlink()
            else:
                shutil.rmtree(p)
    proc_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw(raw_csv)
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = remap_target(df)

    # 1) Held-out test (final reporting only)
    X_cv, X_test, y_cv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )

    # Test set transform pakai scaler/encoder yang di-fit pada full CV pool.
    # Ini bukan leakage: test tetap unseen selama training/seleksi model.
    test_scaler, test_encoder = fit_preprocessors(X_cv)
    Xn_te, Xc_te = transform(X_test, test_scaler, test_encoder)
    torch.save(to_bundle(Xn_te, Xc_te, y_test), proc_dir / "test.pt")
    joblib.dump(test_scaler, proc_dir / "test_num_scaler.joblib")
    joblib.dump(test_encoder, proc_dir / "test_cat_encoder.joblib")

    # 2) Stratified 5-Fold CV pada CV pool
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds_meta = []
    for k, (tr_idx, va_idx) in enumerate(skf.split(X_cv, y_cv)):
        fold_dir = proc_dir / f"fold_{k}"
        info = write_fold(
            fold_dir,
            X_cv.iloc[tr_idx], y_cv[tr_idx],
            X_cv.iloc[va_idx], y_cv[va_idx],
        )
        info["fold"] = k
        folds_meta.append(info)

    cat_cardinalities = folds_meta[0]["cat_cardinalities"]

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "random_state": RANDOM_STATE,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "cat_cardinalities": cat_cardinalities,
        "cat_categories": {
            name: list(map(str, cats))
            for name, cats in zip(CAT_FEATURES, test_encoder.categories_)
        },
        "target_name": TARGET,
        "target_map": {str(k): v for k, v in TARGET_MAP.items()},
        "target_inverse": {str(k): v for k, v in TARGET_INVERSE.items()},
        "n_classes": N_CLASSES,
        "class_merge_note": "Kelas asli 4 dan 5 (n=5, n=7) digabung jadi index 0 ('Low (4-5)').",
        "dropped_features": ["Diastolic (multikolinearitas dengan Systolic)"],
        "test_size": TEST_SIZE,
        "n_splits": N_SPLITS,
        "folds": folds_meta,
        "test_size_n": int(len(y_test)),
        "test_class_dist": dict(sorted(Counter(y_test.tolist()).items())),
    }
    (proc_dir / "_metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    meta = run(root)
    print(json.dumps({k: v for k, v in meta.items() if k != "folds"}, indent=2))
    print("\nFolds summary:")
    for f in meta["folds"]:
        print(
            f"  fold {f['fold']}: train={f['train']} val={f['val']} "
            f"train_dist={f['train_class_dist']} val_dist={f['val_class_dist']}"
        )
