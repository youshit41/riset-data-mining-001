"""
FastAPI endpoint untuk prediksi kualitas tidur.

Jalankan:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    GET  /                  - health check
    GET  /schema            - skema input (untuk Streamlit render form)
    POST /predict           - prediksi kelas + probabilitas + feature attribution
    GET  /metadata          - metadata dataset & model (n_classes, target_map, dst)
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.inference import get_engine
from src.preprocess import CAT_FEATURES, NUM_FEATURES


app = FastAPI(
    title="Sleep Quality Predictor — FT-Transformer",
    version="1.0.0",
    description=(
        "Prediksi kualitas tidur (5 kelas: Low/6/7/8/9) dari fitur aktivitas "
        "dan data wearable. Backend FT-Transformer (Gorishniy et al., 2021)."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    """Input untuk endpoint /predict.

    Catatan: `Diastolic` ikut diterima dari klien untuk kelengkapan tampilan tensi
    (klien mengisi `Systolic/Diastolic`), tetapi model hanya menggunakan `Systolic`.
    """
    Age: int = Field(..., ge=10, le=120, description="Usia dalam tahun")
    Sleep_Duration: float = Field(..., ge=0.0, le=24.0, alias="Sleep Duration",
                                  description="Jam tidur per hari")
    Physical_Activity_Level: int = Field(..., ge=0, le=300, alias="Physical Activity Level",
                                         description="Menit aktivitas fisik per hari")
    Stress_Level: int = Field(..., ge=1, le=10, alias="Stress Level",
                              description="Skala stress 1 (sangat rendah) - 10 (sangat tinggi)")
    Heart_Rate: int = Field(..., ge=30, le=200, alias="Heart Rate",
                            description="Detak jantung istirahat (BPM)")
    Daily_Steps: int = Field(..., ge=0, le=100000, alias="Daily Steps",
                             description="Langkah harian")
    Systolic: int = Field(..., ge=60, le=250, description="Tekanan darah sistolik (mmHg)")
    Diastolic: int | None = Field(None, ge=30, le=200,
                                  description="Tekanan darah diastolik (mmHg) — opsional, tidak dipakai model")

    Gender: Literal["Male", "Female"]
    Occupation: str
    BMI_Category: Literal["Normal", "Overweight", "Obese"] = Field(..., alias="BMI Category")
    Sleep_Disorder: Literal["Insomnia", "No Disorder", "Sleep Apnea"] = Field(..., alias="Sleep Disorder")

    model_config = {"populate_by_name": True}

    @field_validator("Occupation")
    @classmethod
    def occupation_in_known_list(cls, v: str) -> str:
        valid = {
            "Accountant", "Doctor", "Engineer", "Lawyer", "Manager", "Nurse",
            "Sales Representative", "Salesperson", "Scientist", "Software Engineer", "Teacher",
        }
        if v not in valid:
            raise ValueError(f"Occupation harus salah satu dari: {sorted(valid)}")
        return v


class FeatureImportance(BaseModel):
    feature: str
    score: float
    normalized: float


class PredictResponse(BaseModel):
    predicted_index: int
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    feature_importance: list[FeatureImportance]


@app.get("/", summary="Health check")
def root() -> dict:
    return {
        "status": "ok",
        "service": "sleep-quality-predictor",
        "model": "FT-Transformer",
        "docs": "/docs",
    }


@app.get("/schema", summary="Input schema (untuk render form di klien)")
def schema() -> dict:
    return get_engine().input_schema()


@app.get("/metadata", summary="Metadata dataset & model")
def metadata() -> dict:
    eng = get_engine()
    return {
        "n_classes": eng.n_classes,
        "target_inverse": eng.target_inverse,
        "cat_cardinalities": eng.cat_cardinalities,
        "num_features": NUM_FEATURES,
        "cat_features": CAT_FEATURES,
        "model_metadata": eng.metadata,
    }


@app.post("/predict", response_model=PredictResponse, summary="Prediksi kualitas tidur")
def predict(req: PredictRequest) -> dict:
    payload = req.model_dump(by_alias=True)
    payload.pop("Diastolic", None)  # tidak dipakai model
    try:
        result = get_engine().predict(payload, explain=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model belum ter-train. Jalankan: python -m src.modeling --final"
            ),
        ) from exc
    return result
