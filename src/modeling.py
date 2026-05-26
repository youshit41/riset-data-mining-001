"""
Training & evaluasi pada Stratified 5-Fold CV.

Dua model:
- baseline:   XGBoost (gradient boosted trees) — sanity check apakah FT-Transformer
              benar-benar memberi nilai tambah pada dataset 374-row ini.
- main:       FT-Transformer (Gorishniy et al. 2021) via rtdl-revisiting-models.

Metrik (target ordinal, 5 kelas: Low/6/7/8/9):
- accuracy
- macro-F1
- Quadratic Weighted Kappa (QWK) — utama, karena target ordinal

Output:
    models/
        ft_transformer_fold_<k>.pt          # best state_dict per fold
        xgboost_fold_<k>.json
    reports/
        metrics.json                        # mean ± std per metric per model
        figures/
            cv_metrics_box.png
            confusion_matrix_test.png       # FT-Transformer terbaik pada held-out test
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seeds(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- Data loading
def load_fold(proc_dir: Path, k: int) -> dict[str, Any]:
    fold = proc_dir / f"fold_{k}"
    train = torch.load(fold / "train.pt", weights_only=False)
    val = torch.load(fold / "val.pt", weights_only=False)
    cw = torch.load(fold / "class_weights.pt", weights_only=False)
    return {"train": train, "val": val, "class_weights": cw}


def load_test(proc_dir: Path) -> dict[str, torch.Tensor]:
    return torch.load(proc_dir / "test.pt", weights_only=False)


# ---------------------------------------------------------------- Metrics
def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
    }


# ---------------------------------------------------------------- XGBoost baseline
def train_xgboost(
    train: dict, val: dict, n_classes: int, random_state: int = RANDOM_STATE,
):
    import xgboost as xgb

    def to_features(bundle):
        x_num = bundle["x_num"].numpy()
        x_cat = bundle["x_cat"].numpy().astype(np.float32)
        return np.concatenate([x_num, x_cat], axis=1)

    X_tr, y_tr = to_features(train), train["y"].numpy()
    X_va, y_va = to_features(val), val["y"].numpy()

    clf = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        max_depth=4,
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        tree_method="hist",
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    y_pred = clf.predict(X_va)
    return clf, evaluate(y_va, y_pred), y_pred


# ---------------------------------------------------------------- FT-Transformer
class RTDLFTWrapper(nn.Module):
    """Wrapper supaya signature konsisten (x_num, x_cat) -> logits."""
    def __init__(self, n_num: int, cat_cardinalities: list[int], n_classes: int):
        super().__init__()
        from rtdl_revisiting_models import FTTransformer
        self.net = FTTransformer(
            n_cont_features=n_num,
            cat_cardinalities=cat_cardinalities,
            d_out=n_classes,
            **FTTransformer.get_default_kwargs(n_blocks=3),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        return self.net(x_num, x_cat)


def build_ft_transformer(n_num: int, cat_cardinalities: list[int], n_classes: int):
    """Bangun FT-Transformer; fallback ke implementasi minimal jika rtdl tidak ada."""
    try:
        return RTDLFTWrapper(n_num, cat_cardinalities, n_classes)
    except ImportError:
        return MinimalFTTransformer(n_num, cat_cardinalities, n_classes)


class MinimalFTTransformer(nn.Module):
    """Implementasi minimal FT-Transformer untuk fallback bila rtdl tidak terinstall.
    Bukan replika persis paper — gunakan rtdl-revisiting-models untuk hasil resmi."""

    def __init__(self, n_num: int, cat_cardinalities: list[int], n_classes: int,
                 d_token: int = 64, n_blocks: int = 3, n_heads: int = 8):
        super().__init__()
        self.n_num = n_num
        self.num_weight = nn.Parameter(torch.randn(n_num, d_token) * 0.01)
        self.num_bias = nn.Parameter(torch.zeros(n_num, d_token))
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, d_token) for card in cat_cardinalities
        ])
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_token) * 0.01)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads,
            dim_feedforward=128, dropout=0.1,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, n_classes)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        # tokenize numeric: scalar -> d_token
        num_tokens = x_num.unsqueeze(-1) * self.num_weight + self.num_bias
        cat_tokens = torch.stack(
            [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1
        )
        cls = self.cls_token.expand(x_num.size(0), -1, -1)
        tokens = torch.cat([cls, num_tokens, cat_tokens], dim=1)
        out = self.encoder(tokens)
        return self.head(self.norm(out[:, 0]))


@dataclass
class FTTrainConfig:
    n_epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 30


def train_ft_transformer(
    train: dict, val: dict, class_weights: torch.Tensor,
    cat_cardinalities: list[int], n_classes: int,
    cfg: FTTrainConfig = FTTrainConfig(),
):
    set_seeds()
    n_num = train["x_num"].shape[1]
    model = build_ft_transformer(n_num, cat_cardinalities, n_classes).to(DEVICE)

    x_num_tr = train["x_num"].to(DEVICE)
    x_cat_tr = train["x_cat"].to(DEVICE)
    y_tr = train["y"].to(DEVICE)
    x_num_va = val["x_num"].to(DEVICE)
    x_cat_va = val["x_cat"].to(DEVICE)
    y_va = val["y"].to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optim = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
    )

    n = x_num_tr.size(0)
    best_qwk = -1.0
    best_state: dict | None = None
    bad_epochs = 0
    history: list[dict] = []

    for epoch in range(cfg.n_epochs):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        losses = []
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            optim.zero_grad()
            logits = model(x_num_tr[idx], x_cat_tr[idx])
            loss = criterion(logits, y_tr[idx])
            loss.backward()
            optim.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(x_num_va, x_cat_va)
            val_pred = val_logits.argmax(dim=1).cpu().numpy()
        m = evaluate(y_va.cpu().numpy(), val_pred)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **m})

        if m["qwk"] > best_qwk:
            best_qwk = m["qwk"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(x_num_va, x_cat_va).argmax(dim=1).cpu().numpy()
    return model, evaluate(val["y"].numpy(), val_pred), val_pred, history


# ---------------------------------------------------------------- Cross-validation
def run_cv(project_root: Path, n_splits: int = 5) -> dict:
    proc_dir = project_root / "data" / "processed"
    meta = json.loads((proc_dir / "_metadata.json").read_text())
    cat_cardinalities = meta["cat_cardinalities"]
    n_classes = meta["n_classes"]

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    fig_dir = project_root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, list[dict]] = {"xgboost": [], "ft_transformer": []}

    for k in range(n_splits):
        fold = load_fold(proc_dir, k)

        # --- XGBoost baseline ---
        xgb_clf, xgb_metrics, _ = train_xgboost(
            fold["train"], fold["val"], n_classes,
        )
        xgb_clf.save_model(str(models_dir / f"xgboost_fold_{k}.json"))
        results["xgboost"].append({"fold": k, **xgb_metrics})

        # --- FT-Transformer ---
        ft_model, ft_metrics, _, history = train_ft_transformer(
            fold["train"], fold["val"], fold["class_weights"],
            cat_cardinalities, n_classes,
        )
        torch.save(ft_model.state_dict(), models_dir / f"ft_transformer_fold_{k}.pt")
        (models_dir / f"ft_transformer_fold_{k}_history.json").write_text(
            json.dumps(history, indent=2)
        )
        results["ft_transformer"].append({"fold": k, **ft_metrics})

        print(
            f"fold {k}: xgb_qwk={xgb_metrics['qwk']:.3f} "
            f"ft_qwk={ft_metrics['qwk']:.3f}"
        )

    summary = summarize(results)

    # --- Held-out test evaluation untuk FT-Transformer terbaik ---
    test = load_test(proc_dir)
    best_fold = int(np.argmax([r["qwk"] for r in results["ft_transformer"]]))
    ft_best = build_ft_transformer(
        test["x_num"].shape[1], cat_cardinalities, n_classes
    ).to(DEVICE)
    ft_best.load_state_dict(
        torch.load(models_dir / f"ft_transformer_fold_{best_fold}.pt", map_location=DEVICE)
    )
    ft_best.eval()
    with torch.no_grad():
        test_pred = ft_best(
            test["x_num"].to(DEVICE), test["x_cat"].to(DEVICE)
        ).argmax(dim=1).cpu().numpy()
    test_metrics = evaluate(test["y"].numpy(), test_pred)
    cm = confusion_matrix(test["y"].numpy(), test_pred, labels=list(range(n_classes)))

    report = {
        "n_splits": n_splits,
        "n_classes": n_classes,
        "cv": summary,
        "test_holdout": {
            "best_fold": best_fold,
            "metrics": test_metrics,
            "confusion_matrix": cm.tolist(),
        },
    }
    (project_root / "reports").mkdir(exist_ok=True)
    (project_root / "reports" / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


def summarize(results: dict[str, list[dict]]) -> dict:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for model_name, fold_results in results.items():
        out[model_name] = {}
        for metric in ("accuracy", "macro_f1", "qwk"):
            vals = [r[metric] for r in fold_results]
            out[model_name][metric] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "folds": vals,
            }
    return out


def train_final_model(project_root: Path) -> dict:
    """Train satu FT-Transformer 'final' di seluruh CV pool (train+val gabungan).
    Output dipakai oleh src/inference.py untuk serving (FastAPI/Streamlit).

    Saves:
        models/final_ft_transformer.pt
        models/final_num_scaler.joblib
        models/final_cat_encoder.joblib
        models/final_info.json
    """
    set_seeds()
    proc_dir = project_root / "data" / "processed"
    meta = json.loads((proc_dir / "_metadata.json").read_text())
    n_classes = meta["n_classes"]
    cat_cardinalities = meta["cat_cardinalities"]
    n_splits = meta["n_splits"]

    # Gabungkan train+val dari semua fold (akan ada duplikasi sampel karena CV).
    # Cara yang benar: load ulang raw, ulang pipeline preprocessing tanpa CV.
    # Untuk simplisitas: pakai fold_0 train + val gabungan (= seluruh CV pool).
    from src.preprocess import (
        CAT_FEATURES, NUM_FEATURES, RANDOM_STATE, TARGET_MAP, TEST_SIZE,
        load_raw, remap_target, fit_preprocessors, transform, to_bundle,
        compute_class_weights,
    )
    from sklearn.model_selection import train_test_split

    df = load_raw(proc_dir.parent / "raw" / "Sleep_health_and_lifestyle_dataset.csv")
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = remap_target(df)
    X_cv, _, y_cv, _ = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )
    # Split internal validation 10% untuk early stopping.
    X_tr, X_va, y_tr, y_va = train_test_split(
        X_cv, y_cv, test_size=0.10, stratify=y_cv, random_state=RANDOM_STATE,
    )

    num_scaler, cat_encoder = fit_preprocessors(X_tr)
    Xn_tr, Xc_tr = transform(X_tr, num_scaler, cat_encoder)
    Xn_va, Xc_va = transform(X_va, num_scaler, cat_encoder)

    train = to_bundle(Xn_tr, Xc_tr, y_tr)
    val = to_bundle(Xn_va, Xc_va, y_va)
    cw = compute_class_weights(y_tr, n_classes)

    model, metrics, _, history = train_ft_transformer(
        train, val, cw, cat_cardinalities, n_classes,
    )

    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), models_dir / "final_ft_transformer.pt")
    joblib.dump(num_scaler, models_dir / "final_num_scaler.joblib")
    joblib.dump(cat_encoder, models_dir / "final_cat_encoder.joblib")
    info = {
        "training_size": int(len(y_tr)),
        "val_size": int(len(y_va)),
        "val_metrics": metrics,
        "n_epochs_run": len(history),
        "n_classes": n_classes,
    }
    (models_dir / "final_info.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true", help="Run 5-fold CV")
    parser.add_argument("--final", action="store_true",
                        help="Train final serving model (untuk inference)")
    parser.add_argument(
        "--root", type=str, default=str(Path(__file__).resolve().parent.parent),
    )
    args = parser.parse_args()
    root = Path(args.root)
    if args.cv:
        report = run_cv(root)
        print("\n=== CV summary ===")
        print(json.dumps(report["cv"], indent=2))
        print("\n=== Held-out test (FT-Transformer best fold) ===")
        print(json.dumps(report["test_holdout"]["metrics"], indent=2))
    if args.final:
        info = train_final_model(root)
        print("\n=== Final serving model ===")
        print(json.dumps(info, indent=2))
    if not (args.cv or args.final):
        parser.error("Pilih salah satu: --cv atau --final")
