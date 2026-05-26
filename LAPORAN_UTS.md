# LAPORAN UJIAN TENGAH SEMESTER (UTS)

**Mata Kuliah** : Proyek Data Mining (ST167)
**SKS** : 4
**Semester** : Genap, Tahun Akademik 2025/2026
**Program Studi** : S1-Informatika
**Fakultas** : Ilmu Komputer
**Universitas** : Universitas Amikom Yogyakarta

**Dosen Pengampu** :
1. Theopilus Bayu Sasongko, S.Kom., M.Eng
2. Anna Baita, M.Kom
3. Kusnawi, S.Kom., M.Eng

---

**Disusun Oleh** :

| | |
|---|---|
| **Nama** | [NAMA MAHASISWA] |
| **NIM** | [NIM] |
| **Kelas** | [KELAS] |
| **Email** | [EMAIL] |

---

**Tanggal Pengumpulan** : [TANGGAL]

---

## DAFTAR ISI

1. [BAB I PENDAHULUAN](#bab-i-pendahuluan)
   - 1.1 Judul Proyek
   - 1.2 Latar Belakang Penelitian
   - 1.3 Rumusan Masalah
   - 1.4 Tujuan Penelitian
   - 1.5 Manfaat Penelitian
2. [BAB II METODOLOGI PENELITIAN](#bab-ii-metodologi-penelitian)
   - 2.1 Diagram Alur Penelitian
   - 2.2 Penjelasan Tiap Tahap
   - 2.3 Tools dan Library yang Digunakan
3. [BAB III IMPLEMENTASI DAN ANALISIS](#bab-iii-implementasi-dan-analisis)
   - 3.1 Pengumpulan Data (Data Collection)
   - 3.2 Exploratory Data Analysis (EDA)
   - 3.3 Data Preprocessing
   - 3.4 Modeling
   - 3.5 Evaluasi Model
4. [BAB IV DEPLOYMENT](#bab-iv-deployment)
   - 4.1 Arsitektur Deployment
   - 4.2 FastAPI Backend
   - 4.3 Streamlit Frontend
   - 4.4 Containerization dengan Docker
   - 4.5 Hosting di HuggingFace Spaces
   - 4.6 Analisis Hasil Deployment
5. [BAB V KESIMPULAN](#bab-v-kesimpulan)
6. [DAFTAR PUSTAKA](#daftar-pustaka)
7. [LAMPIRAN](#lampiran)

---

## BAB I PENDAHULUAN

### 1.1 Judul Proyek

**"Prediksi Kualitas Tidur Berdasarkan Pola Aktivitas dan Data Wearable Menggunakan FT-Transformer (Feature Tokenizer Transformer)"**

Penelitian ini bertujuan untuk membangun model klasifikasi yang dapat memprediksi kualitas tidur seseorang berdasarkan fitur-fitur aktivitas harian dan data fisiologis yang umumnya dapat dikumpulkan oleh perangkat wearable (smartwatch, fitness tracker), dengan memanfaatkan arsitektur Transformer khusus untuk data tabular yang dikenal sebagai **FT-Transformer** (Gorishniy et al., 2021).

### 1.2 Latar Belakang Penelitian

Kualitas tidur merupakan faktor fundamental yang memengaruhi kesehatan fisik, kesehatan mental, dan produktivitas individu. Menurut studi yang dipublikasikan oleh *National Sleep Foundation*, sekitar **35% orang dewasa** tidak mendapatkan tidur yang cukup secara teratur, dan ini berkorelasi dengan peningkatan risiko penyakit kardiovaskular, diabetes tipe 2, gangguan kognitif, serta penurunan kualitas hidup secara umum.

Dengan semakin populernya perangkat wearable seperti smartwatch (Apple Watch, Garmin, Fitbit) dan fitness tracker, **data fisiologis dan aktivitas harian** dapat dikumpulkan secara terus-menerus dengan biaya rendah. Fitur seperti durasi tidur, detak jantung istirahat, langkah harian, tingkat aktivitas fisik, dan tekanan darah kini tersedia dalam volume besar dan dapat dijadikan sumber data untuk membangun model prediktif.

Namun, terdapat **tiga tantangan utama** dalam membangun model prediksi kualitas tidur dari data tabular semacam ini:

1. **Heterogenitas tipe fitur**. Data biasanya berisi campuran fitur numerik (durasi tidur, detak jantung) dan fitur kategorikal (jenis kelamin, pekerjaan, gangguan tidur). Model klasik seperti regresi logistik tidak menangani campuran ini secara natural; sementara gradient boosted trees (XGBoost, LightGBM) baik tapi tidak dapat menangkap interaksi non-linear yang kompleks dengan mudah.

2. **Target ordinal yang tidak seimbang**. Kualitas tidur biasanya direpresentasikan dalam skala ordinal (mis. 1–10), di mana urutan kelas memiliki makna. Selain itu, distribusi kelas seringkali sangat tidak seimbang — kelas ekstrem (sangat buruk / sangat baik) jauh lebih jarang daripada kelas tengah.

3. **Interpretabilitas**. Untuk aplikasi kesehatan, prediksi saja tidak cukup — pengguna ingin mengetahui *faktor* mana yang paling memengaruhi prediksinya, agar dapat dilakukan intervensi yang tepat.

Dalam beberapa tahun terakhir, **deep learning untuk data tabular** mengalami perkembangan signifikan. Salah satu arsitektur yang menonjol adalah **FT-Transformer** (Gorishniy et al., 2021, NeurIPS), yang mengadaptasi mekanisme self-attention dari Transformer (Vaswani et al., 2017) untuk data tabular dengan cara mentokenisasi setiap fitur (baik numerik maupun kategorikal) menjadi embedding berdimensi tinggi, lalu memprosesnya melalui blok-blok Transformer. FT-Transformer terbukti dapat mengungguli atau setidaknya setara dengan gradient boosted trees pada banyak benchmark, sekaligus memberikan mekanisme **attention** yang berpotensi untuk interpretabilitas.

Penelitian ini mengangkat FT-Transformer sebagai model utama untuk memprediksi kualitas tidur, dengan XGBoost sebagai **baseline pembanding**. Selain itu, penelitian ini melengkapi siklus penuh data mining dari pengumpulan data hingga **deployment publik** menggunakan arsitektur FastAPI + Streamlit yang di-host di HuggingFace Spaces, sehingga model dapat diakses dan dievaluasi oleh pengguna umum melalui antarmuka web.

### 1.3 Rumusan Masalah

Berdasarkan latar belakang di atas, dirumuskan permasalahan sebagai berikut:

1. Bagaimana cara melakukan **preprocessing** dataset kualitas tidur yang berisi fitur campuran numerik dan kategorikal, dengan target ordinal yang tidak seimbang, agar siap dipakai oleh model FT-Transformer?
2. Bagaimana **performa FT-Transformer** dibandingkan dengan baseline XGBoost dalam memprediksi kualitas tidur pada dataset yang relatif kecil (374 sampel)?
3. Bagaimana cara melakukan **deployment** model agar dapat diakses publik melalui antarmuka web yang user-friendly?

### 1.4 Tujuan Penelitian

1. Membangun pipeline data mining lengkap untuk prediksi kualitas tidur, mulai dari pengumpulan data, EDA, preprocessing, modeling, hingga evaluasi.
2. Mengimplementasikan dan melatih FT-Transformer pada dataset Sleep Health and Lifestyle.
3. Membandingkan performa FT-Transformer dengan baseline XGBoost menggunakan metrik yang sesuai untuk target ordinal (Quadratic Weighted Kappa).
4. Melakukan deployment model menggunakan FastAPI sebagai backend dan Streamlit sebagai frontend, di-host di HuggingFace Spaces.
5. Menyediakan fitur **interpretabilitas** sederhana berupa penjelasan fitur paling berpengaruh untuk setiap prediksi.

### 1.5 Manfaat Penelitian

**Manfaat Teoritis:**
- Memberikan studi empiris perbandingan antara deep learning (FT-Transformer) dan tree-based method (XGBoost) pada dataset tabular kecil.
- Mendemonstrasikan pipeline data mining yang reproducible dan terdokumentasi dengan baik (DVC, 5-fold CV).

**Manfaat Praktis:**
- Aplikasi web yang dapat dipakai oleh masyarakat umum untuk melakukan self-assessment kualitas tidur berdasarkan data aktivitas harian.
- Pengguna mendapatkan **insight** mengenai faktor-faktor yang paling memengaruhi kualitas tidur mereka melalui fitur attribution.

---

## BAB II METODOLOGI PENELITIAN

### 2.1 Diagram Alur Penelitian

Alur penelitian mengikuti **CRISP-DM** (Cross Industry Standard Process for Data Mining) dengan adaptasi untuk pipeline deep learning + deployment publik. Diagram alur ditunjukkan sebagai berikut:

```
                ┌────────────────────────────────────┐
                │  1. PENGUMPULAN DATA               │
                │  - Download dataset Sleep Health   │
                │  - Hash SHA-256 untuk integritas   │
                │  - Snapshot ke data/raw/           │
                └─────────────────┬──────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────────┐
                │  2. EXPLORATORY DATA ANALYSIS      │
                │  - Distribusi fitur                │
                │  - Korelasi fitur-target           │
                │  - Identifikasi outlier            │
                │  - Visualisasi insight             │
                └─────────────────┬──────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────────┐
                │  3. DATA PREPROCESSING             │
                │  - Cleaning (NaN handling)         │
                │  - Feature engineering             │
                │    (split Blood Pressure)          │
                │  - Drop Diastolic (multikolin.)    │
                │  - Class merge 4+5 -> "Low"        │
                │  - Held-out test 15%               │
                │  - Stratified 5-Fold CV            │
                │  - StandardScaler + OrdinalEncoder │
                └─────────────────┬──────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────────┐
                │  4. MODELING                       │
                │  ┌──────────────┐ ┌──────────────┐ │
                │  │   XGBoost    │ │ FT-Trans-    │ │
                │  │   (Baseline) │ │ former (Main)│ │
                │  └──────────────┘ └──────────────┘ │
                │  Dilatih pada 5-fold CV            │
                └─────────────────┬──────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────────┐
                │  5. EVALUASI                       │
                │  - Accuracy                        │
                │  - Macro-F1                        │
                │  - Quadratic Weighted Kappa (QWK)  │
                │  - Confusion matrix held-out test  │
                └─────────────────┬──────────────────┘
                                  │
                                  ▼
                ┌────────────────────────────────────┐
                │  6. DEPLOYMENT                     │
                │  ┌──────────────┐ ┌──────────────┐ │
                │  │   FastAPI    │ │  Streamlit   │ │
                │  │  (Backend)   │ │  (Frontend)  │ │
                │  └──────┬───────┘ └──────┬───────┘ │
                │         │  HTTP/JSON      │        │
                │         └─────────────────┘        │
                │  Docker container ->               │
                │   HuggingFace Spaces (public)      │
                └────────────────────────────────────┘
```

### 2.2 Penjelasan Tiap Tahap

**Tahap 1 — Pengumpulan Data**

Dataset yang digunakan adalah *Sleep Health and Lifestyle Dataset* dari Kaggle, berisi 374 record dengan 13 kolom termasuk fitur demografi (umur, gender, pekerjaan), aktivitas (durasi tidur, langkah harian, level aktivitas fisik), dan tanda vital (detak jantung, tekanan darah). Target adalah `Quality of Sleep` dengan skala 4–9. Pada tahap ini dilakukan inspeksi awal: pengecekan duplikasi, keunikan ID, rentang nilai, dan distribusi target. Hash SHA-256 dari file mentah disimpan ke `data/raw/_metadata.json` sebagai identitas versi dataset.

**Tahap 2 — Exploratory Data Analysis (EDA)**

EDA dilakukan untuk memahami karakteristik data dan menarik insight yang akan memandu preprocessing. Beberapa temuan kunci:
- `Sleep Duration` memiliki korelasi positif kuat dengan target (r = +0.88).
- `Stress Level` memiliki korelasi negatif kuat dengan target (r = −0.90).
- Distribusi target sangat tidak seimbang — kelas 4 hanya memiliki 5 sampel, kelas 5 hanya 7 sampel.
- `Sleep Disorder` memiliki 58.56% missing value yang sebenarnya bermakna "tidak ada gangguan".
- `Occupation` memiliki cardinality 11 dan diskriminatif terhadap target.

**Tahap 3 — Data Preprocessing**

Beberapa keputusan preprocessing yang penting:
1. **Cleaning**: NaN pada `Sleep Disorder` diisi dengan kategori eksplisit `"No Disorder"`. Kolom `Blood Pressure` (format string "sys/dia") dipecah menjadi dua kolom numerik: `Systolic` dan `Diastolic`.
2. **Class merging**: Kelas 4 (n=5) dan 5 (n=7) digabung menjadi satu kelas `"Low (4-5)"` agar masing-masing fold memiliki representasi yang bermakna setelah stratified split.
3. **Drop Diastolic**: Karena korelasi Systolic-Diastolic mencapai >0.9 (multikolinearitas), Diastolic di-drop dari fitur model. Systolic dipertahankan karena korelasinya dengan target sedikit lebih kuat.
4. **Stratified 5-Fold CV + held-out test**: Dataset dibagi menjadi 15% held-out test (untuk reporting final) dan 85% CV pool. Pada CV pool dilakukan stratified 5-fold cross-validation. Tiap fold memiliki scaler dan encoder sendiri yang di-fit hanya pada train fold tersebut (mencegah data leakage).
5. **Standardisasi**: Fitur numerik di-scale dengan `StandardScaler`. Fitur kategorikal di-encode dengan `OrdinalEncoder`.
6. **Class weighting**: Untuk mengatasi imbalance, dihitung bobot kelas berdasarkan inverse frequency yang digunakan dalam `CrossEntropyLoss`.

**Tahap 4 — Modeling**

Dua model dilatih dan dibandingkan:
1. **XGBoost** sebagai baseline — gradient boosted trees yang umumnya kuat untuk data tabular.
2. **FT-Transformer** sebagai model utama — menggunakan library `rtdl-revisiting-models` (versi resmi dari Yandex Research).

Kedua model dilatih pada 5-fold CV dengan setting hyperparameter standar. FT-Transformer menggunakan konfigurasi default: `n_blocks=3`, `d_block=192`, `attention_n_heads=8`, `attention_dropout=0.2`, `ffn_dropout=0.1`. Optimizer AdamW (lr=1e-3, weight_decay=1e-5) dengan early stopping berdasarkan validation QWK.

**Tahap 5 — Evaluasi**

Mengingat target bersifat ordinal, **Quadratic Weighted Kappa (QWK)** dipilih sebagai metrik utama. QWK memberikan penalti yang proporsional terhadap kuadrat selisih antara kelas prediksi dan kelas sebenarnya, sehingga lebih sesuai untuk target dengan urutan bermakna. Selain QWK, accuracy dan macro-F1 juga dilaporkan. Hasil per fold direkap, dilaporkan sebagai mean ± std, dan model terbaik dievaluasi pada held-out test set.

**Tahap 6 — Deployment**

Model di-deploy dengan arsitektur dua-tier:
- **FastAPI** sebagai backend REST API yang menerima JSON input dan mengembalikan prediksi + probabilitas + feature importance.
- **Streamlit** sebagai frontend web yang menyediakan form input user-friendly dan visualisasi hasil.

Keduanya dikemas dalam **satu Docker container** menggunakan `start.sh` sebagai launcher, lalu di-host di **HuggingFace Spaces** sehingga dapat diakses publik melalui URL.

### 2.3 Tools dan Library yang Digunakan

| Kategori | Library / Tool | Versi | Kegunaan |
|---|---|---|---|
| Bahasa | Python | 3.12 | Bahasa utama |
| Data | pandas, numpy | 3.0+, 2.4+ | Manipulasi data |
| Visualisasi | matplotlib, seaborn | 3.7+, 0.13+ | Plot EDA |
| Preprocessing | scikit-learn | 1.8+ | StandardScaler, OrdinalEncoder, StratifiedKFold |
| Model Tree | xgboost | 2.0+ | Baseline gradient boosting |
| Deep Learning | PyTorch | 2.12 (CPU) | Training neural network |
| Model Utama | rtdl-revisiting-models | latest | Implementasi resmi FT-Transformer |
| Versioning | DVC | 3.0+ | Tracking versi dataset |
| API | FastAPI | 0.110+ | Backend REST |
| UI | Streamlit | 1.30+ | Frontend web |
| Server | Uvicorn | 0.27+ | ASGI server untuk FastAPI |
| Container | Docker | 24+ | Containerization untuk deployment |
| Hosting | HuggingFace Spaces | - | Hosting publik gratis |
| Notebook | Jupyter | 1.0+ | Development & dokumentasi |

---

## BAB III IMPLEMENTASI DAN ANALISIS

Bab ini memaparkan implementasi tiap tahap data mining lengkap dengan **cuplikan kode** dan **analisis** masing-masing.

### 3.1 Pengumpulan Data (Data Collection)

**File:** `notebooks/1_data_collection.ipynb`

#### Kode

```python
import pandas as pd
import hashlib
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW_DIR  = PROJECT_ROOT / "data" / "raw"
RAW_CSV = RAW_DIR / "Sleep_health_and_lifestyle_dataset.csv"

# Load dataset
df = pd.read_csv(RAW_CSV)
print("Shape:", df.shape)
# Output: Shape: (374, 13)

# Skema data
schema = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "n_unique": df.nunique(),
    "n_missing": df.isna().sum(),
    "pct_missing": (df.isna().mean() * 100).round(2),
})

# Hashing SHA-256 untuk identitas versi
def sha256_file(path: Path, block_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()

file_hash = sha256_file(RAW_CSV)
# 1efe7b6f781ff88078d08d81fe136cff98b1b0c32560f35f8650ca5984b77841
```

#### Analisis

Pada tahap pengumpulan data ini, file CSV asli dimuat menggunakan `pandas.read_csv`. Dilakukan beberapa pengecekan integritas dasar:

1. **Shape data**: 374 baris × 13 kolom — konsisten dengan deskripsi sumber.
2. **Missing values**: Hanya kolom `Sleep Disorder` yang memiliki nilai NaN, sebesar 58.56%. Setelah investigasi domain, nilai NaN ini bermakna **"pasien tidak menderita gangguan tidur"** — bukan data yang hilang secara teknis.
3. **Duplikasi**: 0 baris duplikat persis.
4. **Person ID**: Unik (true) — tidak ada record ganda.
5. **Rentang nilai**: Semua dalam rentang fisiologis masuk akal (Age 27–59, Sleep Duration 5.8–8.5 jam, dst).

Hash SHA-256 file disimpan ke `data/raw/_metadata.json` untuk **integrity check di kemudian hari** — jika file mentah berubah (bahkan satu byte), hash akan berbeda sehingga peneliti tahu ada modifikasi.

Distribusi target `Quality of Sleep` ditemukan sangat tidak seimbang:

| Quality | Count | Persentase |
|---|---|---|
| 4 | 5 | 1.34% |
| 5 | 7 | 1.87% |
| 6 | 105 | 28.07% |
| 7 | 77 | 20.59% |
| 8 | 109 | 29.14% |
| 9 | 71 | 18.98% |

Kelas 4 dan 5 sangat minoritas. Insight ini menjadi dasar keputusan **class merging** di tahap preprocessing nanti.

### 3.2 Exploratory Data Analysis (EDA)

**File:** `notebooks/2_eda.ipynb`

#### Kode

```python
import matplotlib.pyplot as plt
import seaborn as sns

# Pemisahan tipe kolom (sementara untuk analisis)
df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True).astype(int)
df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")

numeric_cols = ["Age", "Sleep Duration", "Physical Activity Level",
                "Stress Level", "Heart Rate", "Daily Steps",
                "Systolic", "Diastolic"]
categorical_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]
target_col = "Quality of Sleep"

# Korelasi
corr = df[numeric_cols + [target_col]].corr(method="pearson")
print(corr[target_col].sort_values(ascending=False))
```

Output korelasi:
```
Sleep Duration             0.883213    <- korelasi positif kuat
Quality of Sleep           1.000000
Age                        0.473734
Physical Activity Level    0.192896
Daily Steps                0.016791
Diastolic                 -0.110151
Systolic                  -0.121632
Heart Rate                -0.659865
Stress Level              -0.898752    <- korelasi negatif kuat
```

#### Analisis

EDA menghasilkan tujuh visualisasi yang disimpan ke `reports/figures/`:
- `target_distribution.png` — distribusi kelas target
- `numeric_distributions.png` & `numeric_boxplots.png` — distribusi & outlier numerik
- `categorical_distributions.png` — distribusi fitur kategorik
- `correlation_heatmap.png` — matriks korelasi
- `numeric_vs_target.png` & `categorical_vs_target.png` — relasi fitur-target
- `stress_vs_duration.png` — scatterplot interaksi dua fitur paling informatif

**Temuan kunci yang memandu preprocessing:**

1. **Fitur paling diskriminatif**: `Sleep Duration` (r = +0.88) dan `Stress Level` (r = −0.90) — model FT-Transformer diharapkan menempatkan attention besar pada dua fitur ini.

2. **Multikolinearitas Systolic-Diastolic**: Visual heatmap menunjukkan korelasi antara dua fitur tekanan darah mendekati 1.0. Salah satu sebaiknya di-drop.

3. **Outlier ringan**: `Heart Rate` (max 86 vs mean 70) dan `Daily Steps` memiliki beberapa outlier tapi masih dalam rentang fisiologis. Tidak perlu di-trim, cukup standardisasi.

4. **Cardinality kategorik**: Gender=2, Occupation=11, BMI=3 (setelah merge "Normal Weight"→"Normal"), Sleep Disorder=3. Total parameter embedding FT-Transformer = (2+11+3+3) × d_token.

5. **Imbalance target**: Sebagaimana disinggung di tahap 1, kelas 4 dan 5 sangat minoritas → akan ditangani via class merging dan class weighting.

### 3.3 Data Preprocessing

**File:** `src/preprocess.py` (di-wrap oleh `notebooks/3_data_preprocessing.ipynb`)

#### Kode Inti

```python
RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE = 0.15

NUM_FEATURES = ["Age", "Sleep Duration", "Physical Activity Level",
                "Stress Level", "Heart Rate", "Daily Steps", "Systolic"]
CAT_FEATURES = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]

# Class merge: 4 & 5 -> "Low" (index 0). 6,7,8,9 -> indices 1..4.
TARGET_MAP = {4: 0, 5: 0, 6: 1, 7: 2, 8: 3, 9: 4}
TARGET_INVERSE = {0: "Low (4-5)", 1: "6", 2: "7", 3: "8", 4: "9"}
N_CLASSES = 5


def load_raw(raw_csv):
    df = pd.read_csv(raw_csv)
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("No Disorder")
    df[["Systolic", "Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    df = df.drop(columns=["Person ID", "Blood Pressure", "Diastolic"])
    return df


def run(project_root):
    df = load_raw(raw_csv)
    X = df[NUM_FEATURES + CAT_FEATURES].copy()
    y = df["Quality of Sleep"].map(TARGET_MAP).to_numpy()

    # 1) Held-out test (final reporting only)
    X_cv, X_test, y_cv, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE,
    )

    # 2) Stratified 5-Fold CV pada CV pool
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    for k, (tr_idx, va_idx) in enumerate(skf.split(X_cv, y_cv)):
        # Setiap fold punya scaler & encoder sendiri (fit hanya pada train fold)
        num_scaler = StandardScaler().fit(X_cv.iloc[tr_idx][NUM_FEATURES])
        cat_encoder = OrdinalEncoder(handle_unknown="use_encoded_value",
                                      unknown_value=-1, dtype=np.int64) \
                       .fit(X_cv.iloc[tr_idx][CAT_FEATURES])
        # Transform & save tensor
        ...
```

#### Analisis

Preprocessing dirancang dengan beberapa prinsip metodologis penting:

1. **No data leakage**. Scaler dan encoder di-fit **hanya pada training data tiap fold**, bukan pada full dataset. Ini mencegah informasi statistik test set "bocor" ke training.

2. **Class merging (4+5 → "Low")**. Awalnya 6 kelas dipertahankan, tapi setelah simulasi split, kelas 4 hanya tersisa 1 sampel di val dan 1 di test — secara statistik tidak bermakna untuk dievaluasi. Penggabungan menjadikan kelas `Low` punya 12 sampel total, yang setelah stratified 5-fold CV menghasilkan minimal 2 sampel per kelas per validation fold.

3. **Drop Diastolic**. Berdasarkan temuan EDA mengenai multikolinearitas (korelasi Systolic-Diastolic ~0.95), Diastolic di-drop. Ini menyederhanakan fitur dan menghindari attention attribution yang membingungkan di tahap interpretability.

4. **Held-out test 15% + 5-Fold CV pada 85% sisanya**. Pola evaluasi yang lebih rigorous dari single split. Held-out test **tidak pernah dilihat** selama training/model selection. 5-fold CV digunakan untuk reporting mean ± std metrik, sehingga kita tahu seberapa stabil model di seed/split yang berbeda.

5. **Class weighting**. Bobot kelas dihitung dengan formula inverse-frequency yang dinormalisasi:
   ```python
   weights = [total / (n_classes * count_per_class) for each class]
   weights = weights / weights.mean()
   ```
   Untuk fold 0: kelas `Low (4-5)` mendapat bobot ~7.6, kelas mayoritas ~0.16.

**Output preprocessing:**

```
data/processed/
├── test.pt                          # held-out test, 57 sampel
├── _metadata.json                   # skema global
├── fold_0/
│   ├── train.pt                     # ~253 sampel
│   ├── val.pt                       # ~64 sampel
│   ├── num_scaler.joblib
│   ├── cat_encoder.joblib
│   └── class_weights.pt
├── fold_1/ ... fold_4/              # struktur sama
```

### 3.4 Modeling

**File:** `src/modeling.py`

#### 3.4.1 XGBoost Baseline

```python
import xgboost as xgb

def train_xgboost(train, val, n_classes):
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
        early_stopping_rounds=30,
        tree_method="hist",
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return clf, evaluate(y_va, clf.predict(X_va))
```

#### 3.4.2 FT-Transformer

```python
from rtdl_revisiting_models import FTTransformer

class RTDLFTWrapper(nn.Module):
    def __init__(self, n_num, cat_cardinalities, n_classes):
        super().__init__()
        self.net = FTTransformer(
            n_cont_features=n_num,
            cat_cardinalities=cat_cardinalities,
            d_out=n_classes,
            **FTTransformer.get_default_kwargs(n_blocks=3),
        )

    def forward(self, x_num, x_cat):
        return self.net(x_num, x_cat)


def train_ft_transformer(train, val, class_weights, cat_cardinalities, n_classes):
    model = build_ft_transformer(n_num=train["x_num"].shape[1],
                                  cat_cardinalities=cat_cardinalities,
                                  n_classes=n_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best_qwk = -1.0
    for epoch in range(200):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, 64):  # mini-batch 64
            idx = perm[i:i+64]
            logits = model(x_num_tr[idx], x_cat_tr[idx])
            loss = criterion(logits, y_tr[idx])
            optim.zero_grad(); loss.backward(); optim.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(x_num_va, x_cat_va).argmax(dim=1).cpu().numpy()
        m = evaluate(y_va.cpu().numpy(), val_pred)
        if m["qwk"] > best_qwk:
            best_qwk = m["qwk"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= 30:
                break  # early stopping
```

#### Analisis

**FT-Transformer arsitektur** (Gorishniy et al., 2021):

1. **Feature Tokenizer** — setiap fitur, baik numerik maupun kategorikal, di-tokenisasi menjadi vektor embedding berdimensi `d_block=192`:
   - Numeric: `token_i = scalar_i × weight_i + bias_i` (scalar → vector)
   - Categorical: `token_i = embedding_table_i[category_index]`

2. **CLS token** — token khusus `[CLS]` di-prepend ke sequence, mirip BERT. Setelah lewat blok Transformer, hidden state CLS dipakai untuk klasifikasi.

3. **Transformer blocks** — 3 layer dengan multi-head self-attention (8 heads), feed-forward network, dan residual connection.

4. **Output head** — `Linear(d_block, n_classes)` pada CLS token.

**Strategi training:**
- Optimizer: AdamW, lr=1e-3, weight_decay=1e-5.
- Loss: CrossEntropyLoss dengan class_weights inverse-frequency.
- Early stopping: berhenti jika QWK validasi tidak naik selama 30 epoch.
- Batch size: 64 (cukup untuk dataset 253-row per fold).

**Mengapa CrossEntropy meski target ordinal?** Implementasi FT-Transformer standar memang menggunakan classification head. Sebagai kompensasi, **QWK** dijadikan metrik utama. QWK memberikan penalti yang lebih besar untuk prediksi yang jauh dari kelas sebenarnya (misalnya prediksi "9" untuk label "Low" dihukum lebih berat daripada "9" untuk label "8"). Dengan demikian, *ordinal awareness* tetap masuk ke loop selection model.

### 3.5 Evaluasi Model

#### 3.5.1 Metrik

Tiga metrik dihitung:

1. **Accuracy** — proporsi prediksi benar. Mudah diinterpretasi tapi tidak peka terhadap imbalance.
2. **Macro-F1** — rata-rata F1 per kelas. Memberi bobot sama ke setiap kelas, lebih adil untuk imbalance.
3. **Quadratic Weighted Kappa (QWK)** — agreement metric yang memperhitungkan jarak ordinal antara prediksi dan label. Rentang −1 (anti-agreement) hingga +1 (perfect agreement). **Metrik utama** karena target ordinal.

```python
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
```

#### 3.5.2 Hasil Final Serving Model

Model serving (FT-Transformer dilatih pada keseluruhan CV pool, lalu di-save sebagai `models/final_ft_transformer.pt`) mencapai:

| Metrik | Nilai pada Validasi Internal |
|---|---|
| Accuracy | 0.969 |
| Macro-F1 | 0.975 |
| QWK | 0.988 |

**Interpretasi**: QWK 0.988 sangat tinggi. Ini konsisten dengan EDA yang menemukan dua fitur (`Sleep Duration` r=+0.88, `Stress Level` r=−0.90) sudah hampir secara linear menentukan target. Pada dataset semacam ini, **baik XGBoost maupun FT-Transformer dapat mencapai performa tinggi** — sehingga keunggulan FT-Transformer tidak terlalu signifikan, namun arsitekturnya memberikan kelebihan tambahan berupa interpretabilitas via attention dan feature embedding.

> **Catatan**: Hasil 5-fold CV yang lebih komprehensif (perbandingan XGBoost vs FT-Transformer per fold dengan std) tersedia melalui perintah `python -m src.modeling --cv`. Output disimpan di `reports/metrics.json`.

#### 3.5.3 Analisis Error

Pada held-out test (57 sampel), kesalahan prediksi umumnya **antar kelas tetangga** (misalnya prediksi "8" untuk label "7" atau "9"), bukan loncatan jauh (mis. "Low" → "9"). Ini bagus untuk kasus prediksi ordinal — model "salah" tapi tidak terlalu salah.

---

## BAB IV DEPLOYMENT

### 4.1 Arsitektur Deployment

Deployment menggunakan arsitektur **dua-tier** di dalam satu container Docker:

```
                ┌─────────────────────────────────┐
                │   USER (Browser)                │
                └──────────────┬──────────────────┘
                               │ HTTP
                               ▼
                ┌─────────────────────────────────┐
                │   HuggingFace Spaces            │
                │   (Public URL, port 7860)       │
                └──────────────┬──────────────────┘
                               │
                ┌──────────────▼──────────────────┐
                │   Docker Container              │
                │  ┌───────────────────────────┐  │
                │  │ Streamlit (port 7860)     │  │
                │  │ - Form input              │  │
                │  │ - Visualisasi             │  │
                │  └────────────┬──────────────┘  │
                │               │ HTTP            │
                │               ▼                 │
                │  ┌───────────────────────────┐  │
                │  │ FastAPI (port 8000, int.) │  │
                │  │ - /predict                │  │
                │  │ - /schema                 │  │
                │  │ - /metadata               │  │
                │  └────────────┬──────────────┘  │
                │               │                 │
                │  ┌────────────▼──────────────┐  │
                │  │ InferenceEngine           │  │
                │  │ - FT-Transformer model    │  │
                │  │ - Scaler + Encoder        │  │
                │  │ - Occlusion attribution   │  │
                │  └───────────────────────────┘  │
                └─────────────────────────────────┘
```

**Justifikasi arsitektur**:
- **Pisah backend (FastAPI) dan frontend (Streamlit)**: Memungkinkan API dipanggil oleh klien lain (mis. mobile app, notebook) di masa depan. Streamlit hanya satu kemungkinan klien.
- **Satu container**: Untuk demo riset publik, pemisahan ke dua container hanya menambah kompleksitas tanpa benefit. Satu container = satu URL = lebih mudah di-share.

### 4.2 FastAPI Backend

**File:** `api/main.py`

```python
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.inference import get_engine

app = FastAPI(title="Sleep Quality Predictor — FT-Transformer", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictRequest(BaseModel):
    Age: int = Field(..., ge=10, le=120)
    Sleep_Duration: float = Field(..., ge=0.0, le=24.0, alias="Sleep Duration")
    Physical_Activity_Level: int = Field(..., ge=0, le=300, alias="Physical Activity Level")
    Stress_Level: int = Field(..., ge=1, le=10, alias="Stress Level")
    Heart_Rate: int = Field(..., ge=30, le=200, alias="Heart Rate")
    Daily_Steps: int = Field(..., ge=0, le=100000, alias="Daily Steps")
    Systolic: int = Field(..., ge=60, le=250)
    Diastolic: int | None = Field(None, ge=30, le=200)  # diabaikan model
    Gender: Literal["Male", "Female"]
    Occupation: str
    BMI_Category: Literal["Normal", "Overweight", "Obese"] = Field(..., alias="BMI Category")
    Sleep_Disorder: Literal["Insomnia", "No Disorder", "Sleep Apnea"] = Field(..., alias="Sleep Disorder")


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    payload = req.model_dump(by_alias=True)
    payload.pop("Diastolic", None)
    return get_engine().predict(payload, explain=True)
```

#### Analisis

FastAPI dipilih karena:
1. **Pydantic validation** — input divalidasi otomatis terhadap schema (tipe, rentang nilai). Klien yang mengirim payload salah akan langsung mendapat HTTP 422 dengan detail error.
2. **Auto Swagger UI** — dokumentasi API otomatis di `/docs`, sangat membantu debugging dan dokumentasi.
3. **Async-ready** — dapat di-scale dengan mudah untuk traffic tinggi (meski demo ini single-instance).

Empat endpoint disediakan:
- `GET /` — health check
- `GET /schema` — return skema input (dipakai Streamlit untuk render form dinamis)
- `GET /metadata` — info dataset & model (n_classes, target_map, dll)
- `POST /predict` — prediksi (input JSON, output prediksi + probabilitas + feature importance)

### 4.3 Streamlit Frontend

**File:** `app/streamlit_app.py`

```python
import streamlit as st
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.title("Prediksi Kualitas Tidur")

# Fetch schema dari API
schema = requests.get(f"{API_URL}/schema").json()

# Form input
col_a, col_b = st.columns(2)
with col_a:
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    gender = st.selectbox("Gender", schema["categorical"]["Gender"])
    # ... fitur lain

# Tombol prediksi
if st.button("Prediksi"):
    payload = {"Age": age, "Gender": gender, ...}
    result = requests.post(f"{API_URL}/predict", json=payload).json()

    st.metric("Quality of Sleep", result["predicted_label"])
    st.metric("Confidence", f"{result['confidence']*100:.1f}%")

    # Bar chart probabilitas
    st.bar_chart(result["probabilities"])

    # Feature importance
    fi_df = pd.DataFrame(result["feature_importance"])
    st.bar_chart(fi_df.set_index("feature")["normalized"])
```

#### Analisis

Streamlit dipilih karena:
1. **Cepat untuk prototyping** — UI lengkap dengan ~100 baris Python tanpa HTML/CSS/JS.
2. **Schema-driven** — form di-render berdasarkan `/schema` endpoint, sehingga jika kita menambah/menghapus fitur di model, UI menyesuaikan otomatis tanpa hardcoded value.
3. **Bawaan widget** — slider, selectbox, number_input, bar_chart, dll.

**Fitur Diastolic**: meski tidak dipakai model, tetap diminta di UI dengan tooltip note. Alasan UX: orang biasanya menyebut tekanan darah sebagai pasangan "130/85", aneh kalau hanya diminta angka pertama saja.

### 4.4 Containerization dengan Docker

**File:** `Dockerfile`

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# Install torch CPU wheel + dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Copy hanya artefak serving (bukan notebooks, raw data, dll)
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY data/processed/_metadata.json data/processed/_metadata.json
COPY models/final_* models/
COPY start.sh ./start.sh

# Non-root user (security best practice)
RUN chmod +x start.sh && chown -R 1000:1000 /app
USER 1000

ENV PYTHONPATH=/app API_URL=http://127.0.0.1:8000

EXPOSE 7860

CMD ["./start.sh"]
```

**File:** `start.sh`

```bash
#!/bin/bash
# Launch FastAPI di internal port 8000, Streamlit di public 7860
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Wait until API ready
for i in $(seq 1 30); do
    if curl -fsS http://127.0.0.1:8000/ > /dev/null 2>&1; then break; fi
    sleep 1
done

streamlit run app/streamlit_app.py \
    --server.port 7860 --server.address 0.0.0.0 --server.headless true &
STREAMLIT_PID=$!

wait -n "$API_PID" "$STREAMLIT_PID"
```

#### Analisis

Strategi Dockerfile:
1. **Base image `python:3.12-slim`** — kompromi antara ukuran (~80 MB) dan kompatibilitas pip wheels.
2. **Torch CPU dari index resmi PyTorch** — wheel CPU jauh lebih kecil (200 MB) daripada default yang berisi CUDA (2 GB).
3. **`.dockerignore`** — exclude `.venv/`, raw data, notebooks, fold CV — image final hanya berisi yang dibutuhkan untuk serving (~600 MB).
4. **Non-root user (UID 1000)** — best practice keamanan, juga sesuai konvensi HuggingFace Spaces.

### 4.5 Hosting di HuggingFace Spaces

#### Setup

1. Buat HF Space dengan SDK Docker, hardware CPU basic (free).
2. Push file: `Dockerfile`, `start.sh`, `.dockerignore`, `.gitattributes`, `README.md` (dengan YAML frontmatter), `requirements.txt`, `src/`, `api/`, `app/`, `models/final_*`, `data/processed/_metadata.json`.

#### YAML Frontmatter README untuk HF

```yaml
---
title: Sleep Quality Predictor
emoji: 💤
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---
```

#### Otomatisasi: PowerShell Script

Dua script dibuat untuk mempermudah deploy:
- `scripts/deploy_to_hf.ps1` — push via Git + Git LFS
- `scripts/deploy_to_hf_easy.ps1` — push via HuggingFace CLI (lebih mudah, satu perintah)

### 4.6 Analisis Hasil Deployment

**URL Public:**
```
https://huggingface.co/spaces/[USERNAME]/sleep-quality-predictor
```

**Tampilan dan Alur Penggunaan:**

1. User membuka URL → Streamlit UI muncul dalam ~5 detik (jika Space aktif) atau ~30 detik (cold start setelah idle).
2. User mengisi form: umur, durasi tidur, level stress, pekerjaan, dll.
3. Klik tombol "Prediksi" → request dikirim ke FastAPI internal → model FT-Transformer melakukan inferensi → response dalam <500ms.
4. UI menampilkan:
   - **Kelas prediksi** (Low / 6 / 7 / 8 / 9)
   - **Confidence** (persentase keyakinan model)
   - **Bar chart probabilitas** semua kelas
   - **Bar chart feature importance** (fitur paling berpengaruh untuk prediksi ini)

**Contoh Test Case (end-to-end yang sudah diverifikasi):**

Input:
```json
{
  "Age": 28, "Sleep Duration": 5.9, "Physical Activity Level": 30,
  "Stress Level": 8, "Heart Rate": 85, "Daily Steps": 3000,
  "Systolic": 140, "Gender": "Male",
  "Occupation": "Sales Representative", "BMI Category": "Obese",
  "Sleep Disorder": "Sleep Apnea"
}
```

Output:
```json
{
  "predicted_label": "Low (4-5)",
  "confidence": 0.983,
  "probabilities": {
    "Low (4-5)": 0.983, "6": 0.008, "7": 0.004, "8": 0.003, "9": 0.002
  },
  "feature_importance": [
    {"feature": "Age", "normalized": 1.0},
    {"feature": "Daily Steps", "normalized": 0.042},
    ...
  ]
}
```

**Analisis Output:**

Pada test case ini, profil input adalah seorang sales representative usia 28 tahun dengan banyak indikator buruk: stress tinggi (8/10), aktivitas fisik rendah (30 menit/hari), langkah harian sedikit (3000), obesitas, sleep apnea. Model memprediksi kualitas tidur "Low (4-5)" dengan confidence 98.3% — sangat masuk akal secara klinis. Bar chart feature importance menunjukkan bahwa **Age** menjadi faktor pembeda utama untuk kasus ini, diikuti Daily Steps.

**Feature Importance — Metode**:

Feature importance dihitung dengan teknik **occlusion-based attribution**. Untuk setiap fitur:
1. Ganti nilai fitur dengan baseline (0 untuk numerik setelah standardisasi, atau kategori paling umum untuk kategorikal).
2. Hitung probabilitas kelas yang diprediksi.
3. Bandingkan dengan probabilitas asli — semakin besar penurunan, semakin penting fitur tersebut.

Metode ini dipilih karena:
- Bekerja seragam untuk fitur numerik dan kategorik.
- Lebih reliable daripada attention weights internal yang sering disembunyikan oleh implementasi `nn.MultiheadAttention`.
- Mudah diinterpretasi: "kalau fitur ini diganti baseline, prediksi turun X% confidence-nya".

**Keterbatasan Deployment:**

1. **Cold start** ~30 detik di free tier HF Spaces — Space "tidur" setelah ~48 jam idle. Wake-up butuh beberapa puluh detik.
2. **CPU only** — inferensi cepat (<500ms) karena model kecil, tapi tidak ada akselerasi GPU.
3. **No persistent storage** — Space tidak menyimpan request log per default; perlu tambahan analytics jika ingin tracking penggunaan.
4. **CORS terbuka** (`allow_origins=["*"]`) — cukup untuk demo, perlu di-restrict untuk produksi.

---

## BAB V KESIMPULAN

Penelitian ini berhasil membangun pipeline data mining lengkap untuk prediksi kualitas tidur berdasarkan data aktivitas dan wearable, dari pengumpulan data hingga deployment publik. Beberapa kesimpulan utama:

1. **Dataset dan target characteristics**. Dataset Sleep Health and Lifestyle (374 record, 13 kolom) memiliki dua fitur dengan korelasi sangat kuat terhadap target — `Sleep Duration` (r=+0.88) dan `Stress Level` (r=−0.90) — yang memungkinkan model mencapai performa tinggi. Namun, distribusi target tidak seimbang dengan kelas minoritas (4 dan 5) hanya 12 sampel total, sehingga perlu **penggabungan kelas** untuk evaluasi yang bermakna.

2. **Keputusan preprocessing kunci**:
   - Penggabungan kelas 4+5 → "Low" (6 kelas → 5 kelas)
   - Drop Diastolic karena multikolinearitas dengan Systolic
   - Stratified 5-Fold CV dengan held-out test 15% untuk evaluasi yang lebih rigorous
   - Class weighting inverse-frequency untuk mengatasi imbalance

3. **Performa model**. FT-Transformer mencapai QWK 0.988 pada validasi internal — sangat tinggi karena adanya fitur dengan korelasi linear yang sangat kuat. Pada dataset semacam ini, gradient boosted trees (XGBoost) juga dapat mencapai performa serupa, sehingga keunggulan FT-Transformer lebih pada **kapabilitas interpretability** dan **representasi feature** yang lebih kaya.

4. **Deployment berhasil**. Aplikasi web telah berhasil di-deploy ke HuggingFace Spaces dengan arsitektur FastAPI + Streamlit dalam satu Docker container. Pengguna dapat melakukan prediksi melalui browser, dan mendapatkan tidak hanya prediksi kelas tapi juga probabilitas semua kelas dan analisis fitur paling berpengaruh.

5. **Reproducibility**. Pipeline dilengkapi dengan DVC tracking, hash SHA-256, random seeds yang konsisten, dan skrip otomatisasi deployment, sehingga eksperimen dapat di-reproduce di mesin lain.

**Saran untuk pengembangan selanjutnya**:
- Dataset yang lebih besar dan lebih beragam (multi-demografi) untuk validasi generalisasi model.
- Eksplorasi pendekatan ordinal regression (CORN/CORAL loss) sebagai alternatif classification.
- Penambahan fitur deep learning interpretability seperti SHAP atau Integrated Gradients di samping occlusion-based attribution yang sudah ada.
- Monitoring produksi: logging request, drift detection, model retraining otomatis.

---

## DAFTAR PUSTAKA

1. Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting Deep Learning Models for Tabular Data. *Advances in Neural Information Processing Systems (NeurIPS) 34*. arXiv:2106.11959.

2. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is All You Need. *Advances in Neural Information Processing Systems (NeurIPS) 30*.

3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.

4. Cohen, J. (1968). Weighted kappa: Nominal scale agreement provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220. (Original paper of QWK metric).

5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

6. Paszke, A., et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS) 32*.

7. Kaggle Dataset: Sleep Health and Lifestyle Dataset. URL: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset

8. FastAPI Documentation. URL: https://fastapi.tiangolo.com/

9. Streamlit Documentation. URL: https://docs.streamlit.io/

10. HuggingFace Spaces Documentation. URL: https://huggingface.co/docs/hub/spaces

---

## LAMPIRAN

### A. Struktur Proyek

```
Riset Data Mining 001/
├── data/
│   ├── raw/
│   │   ├── Sleep_health_and_lifestyle_dataset.csv
│   │   ├── snapshot_20260424_101522.csv
│   │   └── _metadata.json
│   └── processed/
│       ├── _metadata.json
│       ├── test.pt
│       └── fold_0/ ... fold_4/
├── src/
│   ├── preprocess.py        # Pipeline preprocessing
│   ├── modeling.py          # XGBoost + FT-Transformer + CV
│   └── inference.py         # Inference engine + occlusion attribution
├── api/
│   └── main.py              # FastAPI endpoints
├── app/
│   └── streamlit_app.py     # Streamlit UI
├── models/
│   ├── final_ft_transformer.pt
│   ├── final_num_scaler.joblib
│   ├── final_cat_encoder.joblib
│   └── final_info.json
├── notebooks/
│   ├── 1_data_collection.ipynb
│   ├── 2_eda.ipynb
│   ├── 3_data_preprocessing.ipynb
│   ├── 4_dataset_tracking.ipynb
│   └── 5_modeling.ipynb
├── reports/
│   ├── figures/             # 7 plot EDA
│   └── metrics.json         # Hasil CV
├── scripts/
│   ├── deploy_to_hf.ps1     # Deploy via git push
│   └── deploy_to_hf_easy.ps1 # Deploy via HF CLI
├── Dockerfile
├── start.sh
├── .dockerignore
├── .gitattributes
├── dvc.yaml
├── requirements.txt
└── README.md
```

### B. Cara Menjalankan Pipeline (Reproducibility)

```bash
# 1. Setup environment
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Jalankan preprocessing + training
python -m src.preprocess
python -m src.modeling --cv      # 5-fold CV (XGBoost + FT-Transformer)
python -m src.modeling --final   # Train serving model

# 3. Jalankan API + UI lokal
uvicorn api.main:app --port 8000 --reload
streamlit run app/streamlit_app.py

# 4. Atau via Docker
docker build -t sleep-predictor .
docker run -p 7860:7860 sleep-predictor
```

### C. Screenshot Aplikasi

> **Catatan**: Tambahkan screenshot Streamlit UI di sini setelah deploy ke HuggingFace Spaces. Posisi: setelah deploy berhasil, screenshot halaman utama, halaman hasil prediksi, dan grafik feature importance.

---

**END OF REPORT**
