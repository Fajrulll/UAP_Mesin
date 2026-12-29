# 🌿 AirGuard AI — Air Quality Level Classification Web App

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-189AB4)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)

Aplikasi web klasifikasi tingkat kualitas udara (`AQI_Bucket`) berbasis **12 parameter polutan lingkungan** dengan perbandingan dua model *machine learning* tabular: **Multilayer Perceptron (MLP / TensorFlow-Keras)** dan **XGBoost Classifier**.

---

## Identitas Proyek
- **Judul:** AirGuard AI: Air Quality Level Classification Based on Environmental Pollutants Using MLP and XGBoost
- **Penulis:** M. Fajrul Falah Ar-riziq (NIM: 202510370110240)
- **Kelas & Tema:** Pembelajaran Mesin 3 K — *Nature*
- **Repository:** https://github.com/Fajrulll/UAP_Mesin
- **Target Deployment:** Streamlit Community Cloud (Linux CPU)

---

## Ringkasan Dataset & Anti-Leakage Pipeline
- **Sumber Dataset:** Kaggle — [*Air Quality Data in India (2015–2020)*](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) (`city_day.csv`).
- **Jumlah Data Mentah:** 29.531 baris × 16 kolom.
- **Jumlah Data Valid:** **24.850 baris** (hanya menghapus 4.681 baris dengan target `AQI_Bucket` kosong; *tidak* menggunakan `df.dropna()` global).
- **Split Data:** Stratified Train/Test **80% / 20%** (`random_state=42`) → **19.880 latih / 4.970 uji**.
- **Fitur Input (12 Kolom Polutan):**
  `PM2.5`, `PM10`, `NO`, `NO2`, `NOx`, `NH3`, `CO`, `SO2`, `O3`, `Benzene`, `Toluene`, `Xylene`
- **Target (`AQI_Bucket`, Urutan Kelas Tetap):**
  `Good` → `Satisfactory` → `Moderate` → `Poor` → `Very Poor` → `Severe`
- **Aturan Anti-Leakage:**
  1. Menghapus kolom **`AQI`, `City`, dan `Date`** sebelum pemodelan (mencegah *data leakage* karena `AQI_Bucket` diturunkan langsung dari `AQI`).
  2. Melakukan *stratified split* **sebelum** imputasi dan scaling.
  3. Imputasi nilai kosong memakai `SimpleImputer(strategy="median")` yang di-*fit* **hanya** pada data latih.
  4. Normalisasi memakai `StandardScaler()` yang di-*fit* **hanya** pada data latih.

---

## Hasil Evaluasi Model (Data Uji 20% — 4.970 Baris)

| Model | Accuracy | Macro F1 | Weighted F1 | Macro Precision | Macro Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP (TensorFlow/Keras)** | 79.56% | 0.7624 | 0.7944 | 0.7892 | 0.7443 |
| **XGBoost Classifier** | **80.91%** | **0.7868** | **0.8085** | **0.8030** | **0.7733** |

**Model Terbaik:** **XGBoost** (+1.35% Accuracy, +0.0244 Macro F1 dibandingkan MLP).

### Fitur Terpenting (XGBoost)
1. `PM2.5` (29.90%)
2. `PM10` (25.11%)
3. `CO` (14.03%)
4. `O3` (4.71%)

---

## Visualisasi

| Distribusi Kelas | Heatmap Korelasi |
| :---: | :---: |
| ![Class Distribution](assets/class_distribution.png) | ![Correlation Heatmap](assets/correlation_heatmap.png) |

| Confusion Matrix Perbandingan | Learning Curve MLP |
| :---: | :---: |
| ![Confusion Matrix](assets/confusion_matrix_comparison.png) | ![MLP Learning Curve](assets/mlp_learning_curve.png) |

![Feature Importance XGBoost](assets/feature_importance_xgb.png)

---

## Struktur Proyek
```text
UAP_Mesin/
├── data/
│   └── city_day.csv
├── notebooks/
│   └── airguard_training.ipynb
├── models/
│   ├── mlp_model.keras
│   ├── xgb_model.joblib
│   ├── imputer.joblib
│   ├── scaler.joblib
│   ├── label_encoder.joblib
│   └── metrics.json
├── assets/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── mlp_learning_curve.png
│   ├── confusion_matrix_comparison.png
│   └── feature_importance_xgb.png
├── app.py
├── train.py
├── pyproject.toml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Cara Menjalankan di Lokal

1. **Clone repository & masuk ke folder proyek:**
   ```bash
   git clone https://github.com/Fajrulll/UAP_Mesin.git
   cd UAP_Mesin
   ```

2. **Buat virtual environment & install dependensi:**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # Linux / macOS
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **(Opsional) Latih ulang model dari awal:**
   ```bash
   python train.py
   ```

4. **Jalankan aplikasi web Streamlit:**
   ```bash
   streamlit run app.py
   ```
   Akses di browser melalui `http://localhost:8501`.

---

## Fitur Aplikasi Web (`app.py`)
1. **Prediksi Kualitas Udara:**
   - 12 input polutan dalam tata letak 3 kolom lengkap dengan satuan (`µg/m³` / `mg/m³`).
   - 4 **Tombol Preset Demo** 1-klik (*Udara Baik*, *Udara Sedang*, *Udara Buruk*, *Udara Berbahaya*).
   - Pilihan model: `MLP (Deep Learning)`, `XGBoost`, atau `Bandingkan Kedua Model`.
   - Kartu status AQI berkode warna, *confidence score*, grafik probabilitas interaktif (Plotly), dan saran kesehatan.
2. **Perbandingan & Analisis Model:**
   - Metrik dibaca langsung dari `models/metrics.json`, *classification report* per kelas, confusion matrix, learning curve MLP, feature importance XGBoost, serta analisis komparatif.
3. **Tentang Dataset & Metodologi:**
   - Ringkasan dataset, visualisasi EDA, alasan imputasi median, dan penjelasan anti-leakage (pembuangan kolom `AQI`).
