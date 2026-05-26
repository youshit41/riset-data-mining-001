"""
Inference & serving untuk FT-Transformer.

Memuat:
- Model weights dari models/final_ft_transformer.pt
- Scaler & encoder dari models/final_num_scaler.joblib, final_cat_encoder.joblib
- Metadata dari data/processed/_metadata.json

Eksposisi:
- InferenceEngine.predict(payload: dict) -> dict
    Mengembalikan label terprediksi, probabilitas semua kelas, dan attribusi fitur.
- InferenceEngine.attention_attribution(...)
    Ekstrak bobot atensi dari [CLS] token ke setiap fitur (FT-Transformer interpretability).

Dipanggil oleh api/main.py (FastAPI) dan app/streamlit_app.py (jika fallback diaktifkan).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.modeling import build_ft_transformer
from src.preprocess import CAT_FEATURES, NUM_FEATURES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Token order saat masuk transformer: [CLS] + num_features + cat_features.
# Index 0 = CLS, 1..n_num = numeric, n_num+1..end = categorical.
TOKEN_FEATURE_ORDER: list[str] = ["__CLS__"] + NUM_FEATURES + CAT_FEATURES


class InferenceEngine:
    """Wrapper yang load model + preprocessor sekali, lalu siap melayani prediksi."""

    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.models_dir = project_root / "models"
        self.proc_dir = project_root / "data" / "processed"

        self.metadata: dict[str, Any] = json.loads(
            (self.proc_dir / "_metadata.json").read_text()
        )
        self.target_inverse: dict[int, str] = {
            int(k): v for k, v in self.metadata["target_inverse"].items()
        }
        self.cat_categories: dict[str, list[str]] = self.metadata["cat_categories"]
        self.cat_cardinalities: list[int] = self.metadata["cat_cardinalities"]
        self.n_classes: int = self.metadata["n_classes"]

        # Final artifacts (di-save oleh src.modeling --final)
        self.num_scaler = joblib.load(self.models_dir / "final_num_scaler.joblib")
        self.cat_encoder = joblib.load(self.models_dir / "final_cat_encoder.joblib")

        self.model = build_ft_transformer(
            n_num=len(NUM_FEATURES),
            cat_cardinalities=self.cat_cardinalities,
            n_classes=self.n_classes,
        ).to(DEVICE)
        state = torch.load(
            self.models_dir / "final_ft_transformer.pt",
            map_location=DEVICE,
            weights_only=False,
        )
        self.model.load_state_dict(state)
        self.model.eval()

    # ------------------------------------------------------------ Schema helpers
    def input_schema(self) -> dict[str, Any]:
        """Skema input — dipakai Streamlit untuk render form."""
        return {
            "numeric": {
                "Age": {"min": 18, "max": 100, "default": 35, "step": 1},
                "Sleep Duration": {"min": 3.0, "max": 12.0, "default": 7.0, "step": 0.1},
                "Physical Activity Level": {"min": 0, "max": 180, "default": 60, "step": 5},
                "Stress Level": {"min": 1, "max": 10, "default": 5, "step": 1},
                "Heart Rate": {"min": 40, "max": 120, "default": 70, "step": 1},
                "Daily Steps": {"min": 0, "max": 30000, "default": 7000, "step": 100},
                "Systolic": {"min": 80, "max": 200, "default": 120, "step": 1},
                "Diastolic": {"min": 40, "max": 130, "default": 80, "step": 1,
                              "note": "Tidak dipakai model (dropped saat preprocessing). Diminta untuk konsistensi tampilan tensi."},
            },
            "categorical": {
                cat: self.cat_categories[cat] for cat in CAT_FEATURES
            },
            "target_classes": self.target_inverse,
        }

    def _payload_to_df(self, payload: dict[str, Any]) -> pd.DataFrame:
        """Validasi & susun payload jadi DataFrame 1-row sesuai urutan fitur model."""
        missing_num = [k for k in NUM_FEATURES if k not in payload]
        missing_cat = [k for k in CAT_FEATURES if k not in payload]
        if missing_num or missing_cat:
            raise ValueError(
                f"Field hilang: numeric={missing_num} categorical={missing_cat}"
            )
        for cat in CAT_FEATURES:
            if payload[cat] not in self.cat_categories[cat]:
                raise ValueError(
                    f"Nilai '{payload[cat]}' bukan kategori valid untuk '{cat}'. "
                    f"Pilihan: {self.cat_categories[cat]}"
                )
        row = {**{k: payload[k] for k in NUM_FEATURES},
               **{k: payload[k] for k in CAT_FEATURES}}
        return pd.DataFrame([row])

    # ------------------------------------------------------------ Prediksi
    @torch.no_grad()
    def predict(self, payload: dict[str, Any], explain: bool = True) -> dict[str, Any]:
        df = self._payload_to_df(payload)
        x_num = torch.tensor(
            self.num_scaler.transform(df[NUM_FEATURES]).astype(np.float32),
        ).to(DEVICE)
        x_cat = torch.tensor(
            self.cat_encoder.transform(df[CAT_FEATURES]),
            dtype=torch.long,
        ).to(DEVICE)

        logits = self.model(x_num, x_cat)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

        result: dict[str, Any] = {
            "predicted_index": pred_idx,
            "predicted_label": self.target_inverse[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": {
                self.target_inverse[i]: float(probs[i]) for i in range(self.n_classes)
            },
        }
        if explain:
            result["feature_importance"] = self.attention_attribution(x_num, x_cat)
        return result

    # ------------------------------------------------------------ Interpretability
    @torch.no_grad()
    def attention_attribution(
        self, x_num: torch.Tensor, x_cat: torch.Tensor,
    ) -> list[dict[str, float]]:
        """Occlusion-based feature attribution.

        Strategi: untuk setiap fitur, ganti nilainya dengan baseline lalu ukur
        seberapa besar probabilitas kelas yang diprediksi *turun*. Penurunan besar =
        fitur penting. Bekerja seragam untuk fitur numerik & kategorik, lebih
        andal dibanding attention weights internal (yang sering disembunyikan
        rtdl MultiheadAttention).

        Baseline:
            - Numeric : 0.0 (rata-rata setelah standardisasi)
            - Categorical: kategori paling umum di training (index 0 setelah encoding)
        """
        logits = self.model(x_num, x_cat)
        probs = torch.softmax(logits, dim=1)
        top_class = int(probs.argmax(dim=1).item())
        baseline_prob = float(probs[0, top_class].item())

        scores: list[tuple[str, float]] = []

        # --- Numeric: ganti tiap dim dengan 0 (mean setelah standardisasi)
        for i, feat in enumerate(NUM_FEATURES):
            xn_mod = x_num.clone()
            xn_mod[0, i] = 0.0
            p_mod = torch.softmax(self.model(xn_mod, x_cat), dim=1)[0, top_class].item()
            scores.append((feat, baseline_prob - p_mod))

        # --- Categorical: ganti tiap dim dengan modus kategori (index 0)
        for j, feat in enumerate(CAT_FEATURES):
            xc_mod = x_cat.clone()
            xc_mod[0, j] = 0
            p_mod = torch.softmax(self.model(x_num, xc_mod), dim=1)[0, top_class].item()
            scores.append((feat, baseline_prob - p_mod))

        attribution = [{"feature": f, "score": float(s)} for f, s in scores]
        attribution.sort(key=lambda d: abs(d["score"]), reverse=True)
        max_abs = max((abs(d["score"]) for d in attribution), default=1.0) or 1.0
        for d in attribution:
            d["normalized"] = float(abs(d["score"]) / max_abs)
        return attribution


@lru_cache(maxsize=1)
def get_engine() -> InferenceEngine:
    return InferenceEngine(project_root=Path(__file__).resolve().parent.parent)


if __name__ == "__main__":
    engine = get_engine()
    sample = {
        "Age": 35,
        "Sleep Duration": 7.0,
        "Physical Activity Level": 60,
        "Stress Level": 5,
        "Heart Rate": 70,
        "Daily Steps": 7000,
        "Systolic": 120,
        "Gender": "Male",
        "Occupation": "Engineer",
        "BMI Category": "Normal",
        "Sleep Disorder": "No Disorder",
    }
    out = engine.predict(sample)
    print(json.dumps(out, indent=2))
