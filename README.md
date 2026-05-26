---
title: Sleep Quality Predictor
emoji: 💤
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Prediksi kualitas tidur dengan FT-Transformer
---

# Prediksi Kualitas Tidur Berdasarkan Pola Aktivitas dan Data Wearable Menggunakan FT-Transformer (Feature Tokenizer Transformer)

Riset ini memprediksi **Quality of Sleep** dari fitur aktivitas harian dan data wearable menggunakan arsitektur **FT-Transformer** (Gorishniy et al., 2021), dengan **XGBoost** sebagai baseline. Evaluasi dilakukan melalui **Stratified 5-Fold CV** dan held-out test untuk laporan final.

## Dataset

`Sleep_health_and_lifestyle_dataset.csv` — 374 record dengan 13 kolom asli:

| Kolom | Tipe | Keterangan |
|---|---|---|
| Person ID | int | ID unik (di-drop saat preprocessing) |
| Gender | categorical | Male / Female |
| Age | int | 27–59 tahun |
| Occupation | categorical | 11 profesi |
| Sleep Duration | float | Jam tidur per hari |
| **Quality of Sleep** | int | **Target** (asli skala 4–9, diremap 5 kelas) |
| Physical Activity Level | int | Menit aktivitas/hari |
| Stress Level | int | Skala 1–10 |
| BMI Category | categorical | Normal / Overweight / Obese |
| Blood Pressure | string | "Sistolik/Diastolik" — Sistolik dipakai, Diastolik di-drop |
| Heart Rate | int | BPM saat istirahat |
| Daily Steps | int | Langkah harian |
| Sleep Disorder | categorical | None (→ "No Disorder") / Insomnia / Sleep Apnea |

### Target — 5 Kelas (Hasil Remap)
| Index | Quality asli | n |
|---|---|---|
| 0 | **Low (4–5)** — kelas minoritas digabung | 12 |
| 1 | 6 | 105 |
| 2 | 7 | 77 |
| 3 | 8 | 109 |
| 4 | 9 | 71 |

> **Alasan penggabungan**: kelas asli 4 (n=5) dan 5 (n=7) terlalu kecil untuk dipelajari secara terpisah pada dataset 374-row; setelah single split hanya tersisa 1 sampel di val/test.

## Struktur Proyek

```
.
├── data/
│   ├── raw/                              # Dataset asli (di-track oleh DVC)
│   │   └── Sleep_health_and_lifestyle_dataset.csv
│   ├── processed/                        # Tensor siap untuk modeling (regenerated)
│   │   ├── test.pt                       # Held-out test 15%
│   │   ├── fold_0/ ... fold_4/           # 5-Fold CV
│   │   │   ├── train.pt / val.pt
│   │   │   ├── num_scaler.joblib
│   │   │   ├── cat_encoder.joblib
│   │   │   └── class_weights.pt
│   │   └── _metadata.json
│   └── dataset_registry.json
├── src/                                  # Modul Python (importable + dipanggil DVC)
│   ├── preprocess.py                     # Pipeline preprocessing
│   ├── modeling.py                       # XGBoost baseline + FT-Transformer + CV
│   └── inference.py                      # Loader + predict + occlusion attribution
├── api/                                  # FastAPI serving layer
│   └── main.py                           # /predict, /schema, /metadata, /
├── app/                                  # Streamlit frontend
│   └── streamlit_app.py                  # UI form + visualisasi hasil
├── notebooks/
│   ├── 1_data_collection.ipynb
│   ├── 2_eda.ipynb
│   ├── 3_data_preprocessing.ipynb        # Wrapper tipis ke src/preprocess.py
│   ├── 4_dataset_tracking.ipynb
│   └── 5_modeling.ipynb                  # Memanggil src/modeling.py
├── models/                               # Output training (state_dict per fold)
├── reports/
│   ├── metrics.json                      # CV summary + held-out test
│   └── figures/
├── dvc.yaml                              # Pipeline: preprocess → train
├── requirements.txt
└── README.md
```

## Cara Menjalankan

### 1. Setup environment
```bash
python -m venv .venv
.venv\Scripts\activate                   # Windows
# atau: source .venv/bin/activate        # Linux/Mac
pip install -r requirements.txt
```

### 2. Jalankan pipeline
```bash
python -m src.preprocess                 # Re-generate data/processed/
python -m src.modeling --cv              # Train + evaluasi 5-fold CV
```

### 3. Atau via DVC (reproducible)
```bash
dvc repro preprocess
dvc repro train
```

### 4. Atau via notebook
```bash
jupyter lab
# notebooks/1_data_collection.ipynb
# notebooks/2_eda.ipynb
# notebooks/3_data_preprocessing.ipynb
# notebooks/4_dataset_tracking.ipynb
# notebooks/5_modeling.ipynb
```

## Alur Tahapan

1. **Data Collection** (`1_data_collection.ipynb`) — load, inspeksi, snapshot raw, catat SHA-256.
2. **EDA** (`2_eda.ipynb`) — distribusi, korelasi, relasi fitur-target.
3. **Preprocessing** (`3_data_preprocessing.ipynb` + `src/preprocess.py`) — class merge 4+5, drop Diastolic, held-out test + 5-fold CV stratified.
4. **Dataset Tracking** (`4_dataset_tracking.ipynb`) — DVC, `dataset_registry.json`, pipeline.
5. **Modeling** (`5_modeling.ipynb` + `src/modeling.py`) — XGBoost baseline + FT-Transformer, dievaluasi via 5-fold CV.

## Rencana Tahap Selanjutnya

- `6_evaluation.ipynb` — analisis per-kelas, calibration, error analysis pada held-out test.
- `7_interpretability.ipynb` — feature attribution via attention weights FT-Transformer.

## Deployment — FastAPI + Streamlit

Aplikasi siap-deploy: **FastAPI** sebagai backend (serving model) + **Streamlit** sebagai UI.

### Arsitektur
```
[Browser] ──HTTP──> [Streamlit :8501] ──HTTP/JSON──> [FastAPI :8000] ──> [FT-Transformer]
```

### Persiapan: train final model
```bash
python -m src.preprocess         # regenerasi data/processed/
python -m src.modeling --final   # train final model untuk serving
```
Output: `models/final_ft_transformer.pt`, `models/final_num_scaler.joblib`, `models/final_cat_encoder.joblib`, `models/final_info.json`.

### Menjalankan API (terminal 1)
```bash
uvicorn api.main:app --port 8000 --reload
```
Endpoint:
- `GET  /` — health check
- `GET  /schema` — skema input (dipakai Streamlit untuk render form)
- `GET  /metadata` — metadata dataset & model
- `POST /predict` — prediksi (body: JSON sesuai schema)
- `GET  /docs` — Swagger UI

### Menjalankan Streamlit UI (terminal 2)
```bash
streamlit run app/streamlit_app.py
```
Buka `http://localhost:8501` di browser. Untuk mengubah URL API:
```bash
# PowerShell
$env:API_URL = "http://localhost:8000"
# Linux/Mac
export API_URL=http://localhost:8000
```

### Contoh request `/predict` (curl)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Age": 28,
    "Sleep Duration": 5.9,
    "Physical Activity Level": 30,
    "Stress Level": 8,
    "Heart Rate": 85,
    "Daily Steps": 3000,
    "Systolic": 140,
    "Diastolic": 90,
    "Gender": "Male",
    "Occupation": "Sales Representative",
    "BMI Category": "Obese",
    "Sleep Disorder": "Sleep Apnea"
  }'
```

### Response shape
```json
{
  "predicted_index": 0,
  "predicted_label": "Low (4-5)",
  "confidence": 0.98,
  "probabilities": {"Low (4-5)": 0.98, "6": 0.01, "7": 0.005, "8": 0.003, "9": 0.002},
  "feature_importance": [
    {"feature": "Age", "score": 0.34, "normalized": 1.0},
    {"feature": "Daily Steps", "score": 0.014, "normalized": 0.04},
    ...
  ]
}
```

### Catatan implementasi
- **Diastolic**: diterima dari klien (untuk konsistensi tampilan tensi 130/85) tetapi **diabaikan oleh model** karena di-drop saat preprocessing (multikolinearitas dengan Systolic).
- **Feature importance**: dihitung via **occlusion** (ganti fitur dengan nilai baseline, ukur penurunan probabilitas kelas terprediksi). Bekerja untuk fitur numerik & kategorik secara seragam.
- **CORS**: di-allow `*` untuk dev. Restrict ke origin spesifik sebelum deploy ke prod.
- **Caching**: `InferenceEngine` di-cache via `lru_cache` — model di-load sekali saat startup.

## Deploy ke HuggingFace Spaces (Docker)

Repo ini sudah berisi `Dockerfile`, `start.sh`, `.dockerignore`, dan YAML frontmatter HF Spaces di README. Satu container menjalankan **FastAPI** (internal port 8000) + **Streamlit** (public port 7860).

### Prasyarat
1. Akun HuggingFace gratis: <https://huggingface.co/join>
2. Pastikan file model sudah ada (sudah ter-train sebelumnya):
   ```
   models/final_ft_transformer.pt
   models/final_num_scaler.joblib
   models/final_cat_encoder.joblib
   models/final_info.json
   data/processed/_metadata.json
   ```
   Kalau belum: `python -m src.preprocess && python -m src.modeling --final`

### Langkah-langkah

**1. Buat HF Space baru**
- Buka <https://huggingface.co/new-space>
- Owner: akun Anda
- Space name: mis. `sleep-quality-predictor`
- License: pilih sesuai (mis. `mit`)
- **Space SDK: Docker → Blank**
- Hardware: **CPU basic (free)**
- Visibility: Public (boleh Private)

**2. Push kode dari laptop**

**Cara cepat (PowerShell)** — pakai script otomatis:
```powershell
# Ganti USERNAME dan SPACENAME
.\scripts\deploy_to_hf.ps1 `
    -TargetPath C:\dev\hf-space `
    -HfSpaceUrl https://huggingface.co/spaces/USERNAME/sleep-quality-predictor

cd C:\dev\hf-space
git add . ; git commit -m "Initial deployment" ; git push
```
Script ini akan:
- Verifikasi semua artefak (model + scaler + metadata) ada
- Clone HF Space repo (kalau `TargetPath` belum ada)
- Copy 18 file yang dibutuhkan, skip `__pycache__`, `.venv`, raw data, dll
- Normalisasi line endings `start.sh` ke LF
- Setup Git LFS untuk `*.pt` dan `*.joblib`

**Cara manual** kalau tidak pakai script:
```bash
git clone https://huggingface.co/spaces/USERNAME/sleep-quality-predictor hf-space
cd hf-space
# Copy manual: Dockerfile, start.sh, .dockerignore, .gitattributes, README.md,
# requirements.txt, src/, api/, app/, models/final_*, data/processed/_metadata.json
git lfs install
git add . && git commit -m "Initial deployment" && git push
```

**3. Tunggu build**
- Setelah push, HF otomatis build image Docker. Lihat tab "Logs" di Space.
- Build pertama ~5–10 menit (download torch CPU + deps).
- Setelah sukses, app jalan di `https://huggingface.co/spaces/USERNAME/sleep-quality-predictor`.

### Troubleshooting
| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: torch` saat build | Pastikan `requirements.txt` tidak `--index-url` di file (Dockerfile sudah handle ini terpisah) |
| `Permission denied: start.sh` | Pastikan `chmod +x start.sh` di-track Git: `git update-index --chmod=+x start.sh` |
| `File too large` di `git push` | Aktifkan Git LFS untuk `*.pt` dan `*.joblib` (lihat langkah 2) |
| App build sukses tapi UI error | Cek tab "Logs" — biasanya `model file not found` (lupa commit `models/final_*`) |
| Cold start lambat | Wajar di free tier — Space sleep setelah idle, butuh ~30 detik wake up |

### Update model
Setelah train ulang di local, push perubahan ke HF Space:
```bash
cp models/final_* /path/to/hf-space/models/
cd /path/to/hf-space
git add models/ && git commit -m "Update model" && git push
```

### Membuat API public-accessible (opsional)
Default: hanya Streamlit yang terekspos di port 7860; FastAPI hanya internal. Kalau ingin API juga public:
1. Edit `start.sh`: ganti `--host 127.0.0.1` jadi `--host 0.0.0.0` di uvicorn
2. HF Spaces hanya expose satu port — gunakan reverse proxy (nginx) di container, atau split jadi 2 Spaces (1 untuk API, 1 untuk UI)

## Catatan Metodologis

### Mengapa held-out test + 5-fold CV?
Dataset hanya 374 baris. Single train/val/test split menghasilkan estimasi metrik yang fragile (varians tinggi tergantung seed). Kombinasi:
- **15% held-out test** — hanya untuk final reporting, tidak pernah dipakai untuk model selection.
- **5-fold CV pada 85% sisanya** — train + validation. Hyperparameter dan early-stopping berdasarkan fold-level metric.

### Mengapa target diperlakukan sebagai classification multi-kelas, bukan regresi?
Quality of Sleep adalah skala ordinal (Low < 6 < 7 < 8 < 9). Idealnya pakai ordinal regression (CORN/CORAL), tapi:
- Implementasi FT-Transformer standar pakai classification head.
- Sebagai kompensasi, metrik utama adalah **Quadratic Weighted Kappa** yang menghukum prediksi yang jauh dari kelas sebenarnya lebih berat — secara implisit menghargai ordering.

### Mengapa Diastolic di-drop?
Korelasi Systolic-Diastolic ~0.95 di dataset ini (multikolinearitas). Mempertahankan keduanya tidak menambah informasi tapi membingungkan attention attribution di tahap interpretability.

## Referensi

- Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. (2021). *Revisiting Deep Learning Models for Tabular Data*. NeurIPS 2021. — [arXiv:2106.11959](https://arxiv.org/abs/2106.11959)
- Library: [`rtdl-revisiting-models`](https://github.com/yandex-research/rtdl-revisiting-models) — Research on Tabular Deep Learning.
- Chen, T., Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD 2016. — baseline.
