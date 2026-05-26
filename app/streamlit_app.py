"""
Streamlit UI untuk prediksi kualitas tidur.

Jalankan (setelah FastAPI berjalan di port 8000):
    streamlit run app/streamlit_app.py

Untuk mengubah URL API, set environment variable:
    set API_URL=http://localhost:8000        # Windows cmd
    $env:API_URL = "http://localhost:8000"   # PowerShell
    export API_URL=http://localhost:8000     # Linux/Mac
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
REQUEST_TIMEOUT = 30

st.set_page_config(
    page_title="Sleep Quality Predictor",
    page_icon=":sleeping:",
    layout="wide",
)

st.title("Prediksi Kualitas Tidur")
st.caption(
    "FT-Transformer (Gorishniy et al., 2021) untuk klasifikasi ordinal kualitas tidur "
    "berdasarkan aktivitas harian & data wearable."
)


# ----------------------------------------------------------------- API helpers
@st.cache_data(ttl=60)
def fetch_schema() -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_URL}/schema", timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"Tidak bisa fetch /schema: {e}")
        return None


def post_predict(payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        r = requests.post(
            f"{API_URL}/predict", json=payload, timeout=REQUEST_TIMEOUT,
        )
        if r.status_code >= 400:
            st.error(f"API error {r.status_code}: {r.text}")
            return None
        return r.json()
    except requests.RequestException as e:
        st.error(f"Gagal hubungi API: {e}")
        return None


# ----------------------------------------------------------------- API status
with st.sidebar:
    st.subheader("API")
    st.code(API_URL, language="text")
    try:
        health = requests.get(f"{API_URL}/", timeout=5).json()
        st.success(f"Connected. Model: {health.get('model', '?')}")
    except requests.RequestException:
        st.error("API tidak terhubung. Jalankan: `uvicorn api.main:app --port 8000`")
        st.stop()

    st.markdown("---")
    st.subheader("Tentang Model")
    st.markdown(
        "- Arsitektur: **FT-Transformer**\n"
        "- Target: 5 kelas ordinal (`Low`, `6`, `7`, `8`, `9`)\n"
        "- Fitur numerik: 7 (Age, Sleep Duration, dll)\n"
        "- Fitur kategorik: 4 (Gender, Occupation, BMI, Sleep Disorder)\n"
        "- Catatan: input Diastolic diminta untuk kelengkapan tampilan tensi, "
        "tetapi tidak dipakai oleh model (sudah di-drop saat preprocessing karena "
        "multikolinearitas dengan Systolic)."
    )

schema = fetch_schema()
if schema is None:
    st.stop()


# ----------------------------------------------------------------- Form
st.subheader("Input Data")
col_a, col_b = st.columns(2)

with col_a:
    st.markdown("**Demografi & Aktivitas**")
    age = st.number_input(
        "Age (tahun)",
        min_value=int(schema["numeric"]["Age"]["min"]),
        max_value=int(schema["numeric"]["Age"]["max"]),
        value=int(schema["numeric"]["Age"]["default"]),
        step=int(schema["numeric"]["Age"]["step"]),
    )
    gender = st.selectbox("Gender", schema["categorical"]["Gender"])
    occupation = st.selectbox("Occupation", schema["categorical"]["Occupation"])
    bmi = st.selectbox("BMI Category", schema["categorical"]["BMI Category"])
    sleep_disorder = st.selectbox(
        "Sleep Disorder", schema["categorical"]["Sleep Disorder"],
        index=schema["categorical"]["Sleep Disorder"].index("No Disorder"),
    )
    physical = st.slider(
        "Physical Activity Level (menit/hari)",
        min_value=int(schema["numeric"]["Physical Activity Level"]["min"]),
        max_value=int(schema["numeric"]["Physical Activity Level"]["max"]),
        value=int(schema["numeric"]["Physical Activity Level"]["default"]),
        step=int(schema["numeric"]["Physical Activity Level"]["step"]),
    )
    daily_steps = st.number_input(
        "Daily Steps",
        min_value=int(schema["numeric"]["Daily Steps"]["min"]),
        max_value=int(schema["numeric"]["Daily Steps"]["max"]),
        value=int(schema["numeric"]["Daily Steps"]["default"]),
        step=int(schema["numeric"]["Daily Steps"]["step"]),
    )

with col_b:
    st.markdown("**Tidur & Vital Signs**")
    sleep_duration = st.slider(
        "Sleep Duration (jam)",
        min_value=float(schema["numeric"]["Sleep Duration"]["min"]),
        max_value=float(schema["numeric"]["Sleep Duration"]["max"]),
        value=float(schema["numeric"]["Sleep Duration"]["default"]),
        step=float(schema["numeric"]["Sleep Duration"]["step"]),
    )
    stress = st.slider(
        "Stress Level (1-10)",
        min_value=int(schema["numeric"]["Stress Level"]["min"]),
        max_value=int(schema["numeric"]["Stress Level"]["max"]),
        value=int(schema["numeric"]["Stress Level"]["default"]),
        step=int(schema["numeric"]["Stress Level"]["step"]),
    )
    heart_rate = st.number_input(
        "Heart Rate (BPM, saat istirahat)",
        min_value=int(schema["numeric"]["Heart Rate"]["min"]),
        max_value=int(schema["numeric"]["Heart Rate"]["max"]),
        value=int(schema["numeric"]["Heart Rate"]["default"]),
        step=int(schema["numeric"]["Heart Rate"]["step"]),
    )
    st.markdown("**Tekanan Darah (mmHg)**")
    bp_col1, bp_col2 = st.columns(2)
    with bp_col1:
        systolic = st.number_input(
            "Systolic",
            min_value=int(schema["numeric"]["Systolic"]["min"]),
            max_value=int(schema["numeric"]["Systolic"]["max"]),
            value=int(schema["numeric"]["Systolic"]["default"]),
            step=1,
        )
    with bp_col2:
        diastolic = st.number_input(
            "Diastolic",
            min_value=int(schema["numeric"]["Diastolic"]["min"]),
            max_value=int(schema["numeric"]["Diastolic"]["max"]),
            value=int(schema["numeric"]["Diastolic"]["default"]),
            step=1,
            help=schema["numeric"]["Diastolic"].get("note", ""),
        )

predict_button = st.button("Prediksi", type="primary", use_container_width=True)


# ----------------------------------------------------------------- Predict & display
if predict_button:
    payload = {
        "Age": int(age),
        "Sleep Duration": float(sleep_duration),
        "Physical Activity Level": int(physical),
        "Stress Level": int(stress),
        "Heart Rate": int(heart_rate),
        "Daily Steps": int(daily_steps),
        "Systolic": int(systolic),
        "Diastolic": int(diastolic),
        "Gender": gender,
        "Occupation": occupation,
        "BMI Category": bmi,
        "Sleep Disorder": sleep_disorder,
    }
    with st.spinner("Memprediksi..."):
        result = post_predict(payload)
    if result is None:
        st.stop()

    st.markdown("---")
    st.subheader("Hasil Prediksi")

    res_col1, res_col2 = st.columns([1, 2])
    with res_col1:
        st.metric(
            label="Quality of Sleep (prediksi)",
            value=result["predicted_label"],
        )
        st.metric(
            label="Confidence",
            value=f"{result['confidence'] * 100:.1f}%",
        )

    with res_col2:
        st.markdown("**Probabilitas per Kelas**")
        prob_df = pd.DataFrame(
            sorted(result["probabilities"].items(), key=lambda kv: kv[0]),
            columns=["Class", "Probability"],
        )
        st.bar_chart(prob_df.set_index("Class"), height=240)

    st.markdown("---")
    st.subheader("Fitur Paling Berpengaruh")
    st.caption(
        "Attribusi dari attention weights FT-Transformer: seberapa besar "
        "perhatian token `[CLS]` ke tiap fitur saat memprediksi."
    )
    fi_df = pd.DataFrame(result["feature_importance"])
    if not fi_df.empty:
        # Tampilkan top 7 fitur teratas, urut by normalized
        top = fi_df.head(10).copy()
        top["normalized"] = top["normalized"].round(3)
        st.bar_chart(
            top.set_index("feature")["normalized"], height=300,
        )
        with st.expander("Detail skor mentah"):
            st.dataframe(fi_df, use_container_width=True)
    else:
        st.info("Attribusi tidak tersedia.")

    with st.expander("Payload yang dikirim"):
        st.json(payload)
    with st.expander("Response API mentah"):
        st.json(result)
