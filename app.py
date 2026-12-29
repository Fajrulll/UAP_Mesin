"""
AirGuard AI — Web App Klasifikasi Tingkat Kualitas Udara
Author : M. Fajrul Falah Ar-riziq (NIM: 202510370110240)
Kelas  : Pembelajaran Mesin 3 K — Tema: Nature
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow import keras

# ---------------------------------------------------------------------------
# Page Config & Custom CSS (Nature Theme)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AirGuard AI — Klasifikasi Kualitas Udara",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"

FEATURES = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
]

CLASSES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

# Metadata per polutan: label, satuan, min, max, default, step, keterangan
POLLUTANT_META = {
    "PM2.5":   ("PM2.5 (Partikulat Halus)", "µg/m³", 0.0, 1000.0, 48.0, 1.0, "Partikel berdiameter ≤ 2.5 µm"),
    "PM10":    ("PM10 (Partikulat Kasar)", "µg/m³", 0.0, 1000.0, 95.0, 1.0, "Partikel berdiameter ≤ 10 µm"),
    "NO":      ("NO (Nitrogen Monoksida)", "µg/m³", 0.0, 400.0, 10.0, 0.5, "Gas buang kendaraan & pembakaran"),
    "NO2":     ("NO₂ (Nitrogen Dioksida)", "µg/m³", 0.0, 400.0, 22.0, 0.5, "Iritan saluran pernapasan"),
    "NOx":     ("NOx (Nitrogen Oksida)", "µg/m³", 0.0, 500.0, 24.0, 0.5, "Total oksida nitrogen"),
    "NH3":     ("NH₃ (Amonia)", "µg/m³", 0.0, 350.0, 15.0, 0.5, "Emisi pertanian & industri"),
    "CO":      ("CO (Karbon Monoksida)", "mg/m³", 0.0, 200.0, 0.9, 0.05, "Gas tidak berwarna hasil pembakaran tidak sempurna"),
    "SO2":     ("SO₂ (Sulfur Dioksida)", "µg/m³", 0.0, 250.0, 9.0, 0.5, "Emisi batu bara & kilang minyak"),
    "O3":      ("O₃ (Ozon Permukaan)", "µg/m³", 0.0, 300.0, 30.0, 0.5, "Polutan sekunder akibat reaksi fotokimia"),
    "Benzene": ("Benzene", "µg/m³", 0.0, 150.0, 1.5, 0.1, "Senyawa organik volatil (VOC)"),
    "Toluene": ("Toluene", "µg/m³", 0.0, 300.0, 3.0, 0.1, "Pelarut industri & asap kendaraan"),
    "Xylene":  ("Xylene", "µg/m³", 0.0, 150.0, 0.8, 0.1, "Senyawa hidrokarbon aromatik"),
}

# Preset demo 1-klik (nilai realistis dari rentang tiap kelas pada dataset)
PRESETS = {
    "Udara Baik": {
        "PM2.5": 15.0, "PM10": 32.0, "NO": 3.5, "NO2": 10.0, "NOx": 12.0, "NH3": 8.0,
        "CO": 0.35, "SO2": 4.5, "O3": 24.0, "Benzene": 0.4, "Toluene": 1.0, "Xylene": 0.2,
    },
    "Udara Sedang": {
        "PM2.5": 68.0, "PM10": 135.0, "NO": 14.0, "NO2": 32.0, "NOx": 30.0, "NH3": 20.0,
        "CO": 1.15, "SO2": 12.0, "O3": 36.0, "Benzene": 2.2, "Toluene": 6.5, "Xylene": 1.1,
    },
    "Udara Buruk": {
        "PM2.5": 112.0, "PM10": 215.0, "NO": 30.0, "NO2": 48.0, "NOx": 52.0, "NH3": 34.0,
        "CO": 1.85, "SO2": 18.0, "O3": 45.0, "Benzene": 4.2, "Toluene": 14.0, "Xylene": 2.4,
    },
    "Udara Berbahaya": {
        "PM2.5": 285.0, "PM10": 430.0, "NO": 78.0, "NO2": 82.0, "NOx": 115.0, "NH3": 62.0,
        "CO": 5.20, "SO2": 35.0, "O3": 58.0, "Benzene": 12.5, "Toluene": 38.0, "Xylene": 6.5,
    },
}

AQI_STYLE = {
    "Good": {
        "label_id": "Baik",
        "bg": "#1B5E20",
        "soft_bg": "#E8F5E9",
        "border": "#2E7D32",
        "text": "#FFFFFF",
        "icon": "🍃",
        "advice": "Kualitas udara sangat bersih dan aman. Sangat ideal untuk aktivitas luar ruangan dan olahraga.",
    },
    "Satisfactory": {
        "label_id": "Memuaskan",
        "bg": "#558B2F",
        "soft_bg": "#F1F8E9",
        "border": "#7CB342",
        "text": "#FFFFFF",
        "icon": "🌿",
        "advice": "Kualitas udara tergolong baik. Kelompok yang sangat sensitif sebaiknya tetap memantau gejala pernapasan.",
    },
    "Moderate": {
        "label_id": "Sedang",
        "bg": "#F9A825",
        "soft_bg": "#FFFDE7",
        "border": "#FBC02D",
        "text": "#212121",
        "icon": "⚠️",
        "advice": "Individu dengan asma, penyakit jantung, atau anak-anak disarankan mengurangi aktivitas fisik berat di luar ruangan.",
    },
    "Poor": {
        "label_id": "Buruk",
        "bg": "#EF6C00",
        "soft_bg": "#FFF3E0",
        "border": "#F57C00",
        "text": "#FFFFFF",
        "icon": "😷",
        "advice": "Gunakan masker (N95/KF94) saat beraktivitas di luar. Batasi paparan udara terbuka, terutama bagi kelompok rentan.",
    },
    "Very Poor": {
        "label_id": "Sangat Buruk",
        "bg": "#C62828",
        "soft_bg": "#FFEBEE",
        "border": "#D32F2F",
        "text": "#FFFFFF",
        "icon": "🚨",
        "advice": "Hindari aktivitas luar ruangan yang tidak perlu. Tutup jendela rapat dan gunakan pembersih udara (air purifier) jika tersedia.",
    },
    "Severe": {
        "label_id": "Berbahaya",
        "bg": "#6A1B2A",
        "soft_bg": "#FCE4EC",
        "border": "#880E4F",
        "text": "#FFFFFF",
        "icon": "☠️",
        "advice": "Peringatan kesehatan darurat! Tetap berada di dalam ruangan dengan ventilasi tertutup dan segera cari bantuan medis jika sesak napas.",
    },
}

st.markdown("""
<style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #1B5E20 0%, #2E7D32 55%, #4CAF50 100%);
        color: #FFFFFF;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(27, 94, 32, 0.18);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 2.0rem;
        font-weight: 800;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.98rem;
        opacity: 0.94;
    }
    .badge-row {
        margin-top: 0.7rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .aqi-card {
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.10);
        margin-bottom: 0.85rem;
    }
    .aqi-card .aqi-model {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        opacity: 0.88;
        font-weight: 700;
    }
    .aqi-card .aqi-status {
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.2rem 0;
    }
    .aqi-card .aqi-conf {
        font-size: 0.95rem;
        font-weight: 600;
        opacity: 0.95;
    }
    .advice-box {
        border-left: 5px solid;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        font-size: 0.93rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: #F7FAF6;
        border: 1px solid #DCE7DA;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        text-align: center;
    }
    .metric-card .m-label {
        font-size: 0.8rem;
        color: #4A634C;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-card .m-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #1B5E20;
        margin-top: 0.2rem;
    }
    .metric-card .m-sub {
        font-size: 0.78rem;
        color: #607D63;
    }
    .footer-note {
        text-align: center;
        color: #5C6F5E;
        font-size: 0.82rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E0E8DF;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model & preprocessor AirGuard AI...")
def load_artifacts():
    required = [
        MODELS_DIR / "mlp_model.keras",
        MODELS_DIR / "xgb_model.joblib",
        MODELS_DIR / "imputer.joblib",
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "label_encoder.joblib",
        MODELS_DIR / "metrics.json",
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"Artefak model belum lengkap di folder models/: {', '.join(missing)}. "
            "Jalankan `python train.py` terlebih dahulu."
        )

    mlp = keras.models.load_model(MODELS_DIR / "mlp_model.keras")
    xgb = joblib.load(MODELS_DIR / "xgb_model.joblib")
    imputer = joblib.load(MODELS_DIR / "imputer.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.joblib")
    with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return mlp, xgb, imputer, scaler, label_encoder, metrics


def predict_single(raw_values: dict[str, float], model_obj, imputer, scaler, is_mlp: bool) -> tuple[str, float, np.ndarray]:
    df_in = pd.DataFrame([[raw_values[f] for f in FEATURES]], columns=FEATURES)
    X_imp = imputer.transform(df_in)
    X_scaled = scaler.transform(X_imp)

    if is_mlp:
        probs = model_obj.predict(X_scaled, verbose=0)[0]
    else:
        probs = model_obj.predict_proba(X_scaled)[0]

    pred_idx = int(np.argmax(probs))
    return CLASSES[pred_idx], float(probs[pred_idx]), probs


def render_aqi_card(model_title: str, pred_class: str, confidence: float) -> None:
    st_info = AQI_STYLE[pred_class]
    st.markdown(f"""
    <div class="aqi-card" style="background:{st_info['bg']}; color:{st_info['text']};">
        <div class="aqi-model">{model_title}</div>
        <div class="aqi-status">{st_info['icon']} {pred_class} ({st_info['label_id']})</div>
        <div class="aqi-conf">Skor Kepercayaan (Confidence): {confidence * 100:.2f}%</div>
    </div>
    <div class="advice-box" style="background:{st_info['soft_bg']}; border-left-color:{st_info['border']}; color:#222;">
        <strong>Saran Kesehatan:</strong> {st_info['advice']}
    </div>
    """, unsafe_allow_html=True)


def make_prob_chart(probs_dict: dict[str, np.ndarray], title: str) -> go.Figure:
    fig = go.Figure()
    bar_colors = [AQI_STYLE[c]["border"] for c in CLASSES]

    if len(probs_dict) == 1:
        name, probs = next(iter(probs_dict.items()))
        fig.add_trace(go.Bar(
            x=CLASSES,
            y=probs * 100,
            marker_color=bar_colors,
            text=[f"{p * 100:.1f}%" for p in probs],
            textposition="outside",
            name=name,
        ))
    else:
        model_colors = {"MLP (Deep Learning)": "#2E7D32", "XGBoost": "#1565C0"}
        for name, probs in probs_dict.items():
            fig.add_trace(go.Bar(
                x=CLASSES,
                y=probs * 100,
                name=name,
                marker_color=model_colors.get(name, "#4CAF50"),
                text=[f"{p * 100:.1f}%" for p in probs],
                textposition="outside",
            ))

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#1B5E20")),
        yaxis=dict(title="Probabilitas (%)", range=[0, 112], gridcolor="#E6ECE5"),
        xaxis=dict(title="Kategori AQI_Bucket"),
        barmode="group",
        height=370,
        margin=dict(l=40, r=20, t=55, b=45),
        plot_bgcolor="#FAFCF9",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Initialize Session State for Inputs
# ---------------------------------------------------------------------------
for feat in FEATURES:
    key = f"input_{feat}"
    if key not in st.session_state:
        st.session_state[key] = float(POLLUTANT_META[feat][4])


def apply_preset(preset_name: str) -> None:
    vals = PRESETS[preset_name]
    for feat, val in vals.items():
        st.session_state[f"input_{feat}"] = float(val)


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <h1>🌿 AirGuard AI</h1>
    <p>Klasifikasi Tingkat Kualitas Udara Berbasis 12 Parameter Polutan Lingkungan Menggunakan <strong>MLP (Deep Learning)</strong> dan <strong>XGBoost</strong></p>
    <div class="badge-row">
        <span class="hero-badge">Pembelajaran Mesin 3 K — Nature</span>
        <span class="hero-badge">M. Fajrul Falah Ar-riziq (202510370110240)</span>
        <span class="hero-badge">6 Kelas AQI_Bucket</span>
        <span class="hero-badge">Anti-Leakage Pipeline</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Load artifacts safely
try:
    mlp_model, xgb_model, imputer, scaler, label_encoder, metrics = load_artifacts()
except Exception as exc:
    st.error(f"Gagal memuat artefak model: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_pred, tab_comp, tab_about = st.tabs([
    "🔮 Prediksi Kualitas Udara",
    "📊 Perbandingan & Analisis Model",
    "📚 Tentang Dataset & Metodologi",
])

# ===========================================================================
# TAB 1 — PREDIKSI KUALITAS UDARA
# ===========================================================================
with tab_pred:
    st.subheader("Simulasi & Prediksi Kualitas Udara")
    st.write("Pilih **Preset Demo** untuk pengujian cepat 1-klik, atau masukkan konsentrasi 12 polutan secara manual.")

    # Preset buttons
    p_cols = st.columns(4)
    preset_icons = {
        "Udara Baik": "🍃",
        "Udara Sedang": "⚠️",
        "Udara Buruk": "😷",
        "Udara Berbahaya": "🚨",
    }
    for col, pname in zip(p_cols, PRESETS.keys()):
        with col:
            st.button(
                f"{preset_icons[pname]} {pname}",
                width="stretch",
                on_click=apply_preset,
                args=(pname,),
                key=f"btn_{pname}",
            )

    st.markdown("---")
    st.markdown("#### Input 12 Parameter Polutan")

    input_values: dict[str, float] = {}
    cols_3 = st.columns(3)
    for idx, feat in enumerate(FEATURES):
        label, unit, min_v, max_v, default_v, step_v, help_txt = POLLUTANT_META[feat]
        with cols_3[idx % 3]:
            input_values[feat] = st.number_input(
                f"{label} ({unit})",
                min_value=float(min_v),
                max_value=float(max_v),
                step=float(step_v),
                format="%.2f",
                help=help_txt,
                key=f"input_{feat}",
            )

    st.markdown("#### Pilih Model Prediksi")
    m_col1, m_col2 = st.columns([2, 1])
    with m_col1:
        model_choice = st.radio(
            "Model yang digunakan:",
            options=["Bandingkan Kedua Model", "XGBoost", "MLP (Deep Learning)"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with m_col2:
        predict_clicked = st.button("🚀 Prediksi Kualitas Udara", type="primary", width="stretch")

    # Show prediction result on button click (or store last run cleanly)
    if predict_clicked or "has_predicted" in st.session_state:
        st.session_state["has_predicted"] = True
        st.markdown("---")
        st.markdown("### Hasil Prediksi")

        if model_choice == "MLP (Deep Learning)":
            pred_cls, conf, probs = predict_single(input_values, mlp_model, imputer, scaler, is_mlp=True)
            render_aqi_card("MLP (Deep Learning — TensorFlow/Keras)", pred_cls, conf)
            st.plotly_chart(
                make_prob_chart({"MLP (Deep Learning)": probs}, "Distribusi Probabilitas 6 Kelas — MLP"),
                width="stretch",
            )

        elif model_choice == "XGBoost":
            pred_cls, conf, probs = predict_single(input_values, xgb_model, imputer, scaler, is_mlp=False)
            render_aqi_card("XGBoost Classifier", pred_cls, conf)
            st.plotly_chart(
                make_prob_chart({"XGBoost": probs}, "Distribusi Probabilitas 6 Kelas — XGBoost"),
                width="stretch",
            )

        else:
            mlp_cls, mlp_conf, mlp_probs = predict_single(input_values, mlp_model, imputer, scaler, is_mlp=True)
            xgb_cls, xgb_conf, xgb_probs = predict_single(input_values, xgb_model, imputer, scaler, is_mlp=False)

            c_left, c_right = st.columns(2)
            with c_left:
                render_aqi_card("MLP (Deep Learning)", mlp_cls, mlp_conf)
            with c_right:
                render_aqi_card("XGBoost Classifier", xgb_cls, xgb_conf)

            if mlp_cls == xgb_cls:
                st.success(f"Kedua model sepakat memprediksi kategori **{mlp_cls} ({AQI_STYLE[mlp_cls]['label_id']})**.")
            else:
                st.warning(
                    f"Terdapat perbedaan prediksi: **MLP → {mlp_cls}** ({mlp_conf*100:.1f}%) "
                    f"vs **XGBoost → {xgb_cls}** ({xgb_conf*100:.1f}%)."
                )

            st.plotly_chart(
                make_prob_chart(
                    {"MLP (Deep Learning)": mlp_probs, "XGBoost": xgb_probs},
                    "Perbandingan Probabilitas 6 Kelas: MLP vs XGBoost",
                ),
                width="stretch",
            )


# ===========================================================================
# TAB 2 — PERBANDINGAN & ANALISIS MODEL
# ===========================================================================
with tab_comp:
    st.subheader("Evaluasi & Perbandingan Performa Model")
    mlp_m = metrics["models"]["mlp"]
    xgb_m = metrics["models"]["xgboost"]
    best_model = metrics.get("best_model", "XGBoost")

    # KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="m-label">Model Terbaik</div>
            <div class="m-val">{best_model}</div>
            <div class="m-sub">Berdasarkan Akurasi Data Uji</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="m-label">Akurasi XGBoost</div>
            <div class="m-val">{xgb_m['accuracy'] * 100:.2f}%</div>
            <div class="m-sub">Macro F1: {xgb_m['macro_f1']:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="m-label">Akurasi MLP</div>
            <div class="m-val">{mlp_m['accuracy'] * 100:.2f}%</div>
            <div class="m-sub">Macro F1: {mlp_m['macro_f1']:.4f}</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        diff_acc = (xgb_m["accuracy"] - mlp_m["accuracy"]) * 100
        sign = "+" if diff_acc >= 0 else ""
        st.markdown(f"""
        <div class="metric-card">
            <div class="m-label">Selisih Akurasi</div>
            <div class="m-val">{sign}{diff_acc:.2f}%</div>
            <div class="m-sub">XGBoost vs MLP</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("#### Tabel Ringkasan Metrik (Data Uji 20%)")
    comp_df = pd.DataFrame([
        {
            "Model": "MLP (TensorFlow/Keras)",
            "Accuracy": f"{mlp_m['accuracy']*100:.2f}%",
            "Macro F1": f"{mlp_m['macro_f1']:.4f}",
            "Weighted F1": f"{mlp_m['weighted_f1']:.4f}",
            "Macro Precision": f"{mlp_m['macro_precision']:.4f}",
            "Macro Recall": f"{mlp_m['macro_recall']:.4f}",
        },
        {
            "Model": "XGBoost Classifier",
            "Accuracy": f"{xgb_m['accuracy']*100:.2f}%",
            "Macro F1": f"{xgb_m['macro_f1']:.4f}",
            "Weighted F1": f"{xgb_m['weighted_f1']:.4f}",
            "Macro Precision": f"{xgb_m['macro_precision']:.4f}",
            "Macro Recall": f"{xgb_m['macro_recall']:.4f}",
        },
    ])
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Classification report per class expander
    with st.expander("Lihat Classification Report Per Kelas"):
        rep_col1, rep_col2 = st.columns(2)
        with rep_col1:
            st.markdown("**MLP (Deep Learning)**")
            mlp_rep = pd.DataFrame(mlp_m["classification_report"]).T.loc[CLASSES, ["precision", "recall", "f1-score", "support"]]
            st.dataframe(mlp_rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}), width="stretch")
        with rep_col2:
            st.markdown("**XGBoost Classifier**")
            xgb_rep = pd.DataFrame(xgb_m["classification_report"]).T.loc[CLASSES, ["precision", "recall", "f1-score", "support"]]
            st.dataframe(xgb_rep.style.format({"precision": "{:.3f}", "recall": "{:.3f}", "f1-score": "{:.3f}", "support": "{:.0f}"}), width="stretch")

    st.markdown("---")
    st.markdown("#### Confusion Matrix Perbandingan")
    cm_path = ASSETS_DIR / "confusion_matrix_comparison.png"
    if cm_path.exists():
        st.image(str(cm_path), width="stretch", caption="Perbandingan Confusion Matrix ternormalisasi pada data uji (20%).")

    vis_col1, vis_col2 = st.columns(2)
    with vis_col1:
        st.markdown("#### Learning Curve MLP")
        lc_path = ASSETS_DIR / "mlp_learning_curve.png"
        if lc_path.exists():
            st.image(str(lc_path), width="stretch", caption=f"Pelatihan berhenti otomatis di epoch ke-{mlp_m.get('epochs_trained', '-')}.")
    with vis_col2:
        st.markdown("#### Feature Importance XGBoost")
        fi_path = ASSETS_DIR / "feature_importance_xgb.png"
        if fi_path.exists():
            st.image(str(fi_path), width="stretch", caption="Kontribusi relatif masing-masing polutan terhadap keputusan klasifikasi XGBoost.")

    st.markdown("#### Analisis Perbandingan Model")
    top_feats = list(metrics.get("feature_importance_xgb", {}).keys())[:3]
    top_feats_str = ", ".join(top_feats) if top_feats else "PM2.5, PM10, CO"
    st.info(
        f"Pada dataset tabular polutan udara ini, **{best_model}** mencapai performa lebih unggul "
        f"(Akurasi XGBoost **{xgb_m['accuracy']*100:.2f}%** vs MLP **{mlp_m['accuracy']*100:.2f}%**; "
        f"Macro F1 XGBoost **{xgb_m['macro_f1']:.4f}** vs MLP **{mlp_m['macro_f1']:.4f}**).\n\n"
        f"- **Karakteristik Data Tabular:** Aturan penetapan kategori kualitas udara (`AQI_Bucket`) bersifat *axis-aligned threshold* "
        f"terhadap polutan dominan (seperti **{top_feats_str}**). Model berbasis pohon keputusan seperti **XGBoost** sangat alami dalam "
        f"mempelajari batas ambang non-linear dan interaksi fitur secara diskrit.\n"
        f"- **Peran Imputasi & Distribusi:** Sebaran konsentrasi polutan sangat miring ke kanan (*right-skewed*) dengan nilai ekstrem pada kelas `Very Poor` dan `Severe`. "
        f"XGBoost tahan terhadap *outlier* dan *skewness*, sedangkan **MLP** memerlukan normalisasi (`StandardScaler`), `BatchNormalization`, dan `Dropout` agar stabil dan tidak *overfitting*.\n"
        f"- **Kelas Minoritas:** Pada kelas yang lebih sedikit (`Good` dan `Severe`), evaluasi menggunakan **Macro F1** penting agar kualitas prediksi kelas minoritas tetap terlihat jelas."
    )


# ===========================================================================
# TAB 3 — TENTANG DATASET & METODOLOGI
# ===========================================================================
with tab_about:
    st.subheader("Tentang Dataset & Alur Metodologi")
    ds = metrics["dataset"]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Data Valid", f"{ds['total_valid_rows']:,} baris")
    d2.metric("Data Latih (80%)", f"{ds['train_rows']:,} baris")
    d3.metric("Data Uji (20%)", f"{ds['test_rows']:,} baris")
    d4.metric("Jumlah Fitur", f"{len(ds['features'])} polutan")

    st.markdown("""
    **Sumber Dataset:** Kaggle — *Air Quality Data in India (2015–2020)* (`rohanrao/air-quality-data-in-india`), file `city_day.csv`.

    #### Aturan Anti-Leakage & Preprocessing
    1. **Pembuangan Kolom `AQI`, `City`, dan `Date`:**
       Kolom **`AQI` wajib dibuang** karena target `AQI_Bucket` diturunkan secara langsung dari nilai `AQI`. Memasukkan `AQI` akan menyebabkan *data leakage* sehingga akurasi menjadi tidak realistis (~100%) dan model tidak berguna saat dipakai dari sensor polutan asli. Kolom `City` dan `Date` juga dibuang agar model fokus pada hubungan kimiawi konsentrasi polutan.
    2. **Hanya Menghapus Baris Target Kosong:**
       Tidak digunakan `df.dropna()` global karena akan membuang lebih dari separuh dataset (hanya ~6.200 baris tersisa). Dengan hanya menghapus baris yang `AQI_Bucket`-nya kosong, tersisa **24.850 baris** data valid.
    3. **Stratified Split 80% / 20% Sebelum Preprocessing:**
       Pemisahan data latih dan uji dilakukan secara terstratifikasi (`random_state=42`) **sebelum** imputasi maupun scaling untuk mencegah kebocoran informasi distribusi data uji ke proses pelatihan.
    4. **Imputasi Median (`SimpleImputer(strategy="median")`):**
       Konsentrasi polutan udara memiliki distribusi menceng kanan (*right-skewed*) dengan banyak *outlier* ekstrem. Oleh karena itu, **median** jauh lebih representatif dan stabil dibandingkan rata-rata (*mean*). Imputer di-*fit* **hanya** pada data latih.
    5. **Scaling (`StandardScaler`):**
       Menyamakan skala 12 fitur polutan agar konvergensi jaringan saraf (MLP) berlangsung cepat dan stabil. Scaler di-*fit* **hanya** pada data latih.
    6. **Urutan Kelas Tetap:**
       Target `AQI_Bucket` dienkode dengan urutan ordinal: `Good → Satisfactory → Moderate → Poor → Very Poor → Severe`.
    """)

    eda1, eda2 = st.columns(2)
    with eda1:
        st.markdown("#### Distribusi Kelas Target")
        cd_path = ASSETS_DIR / "class_distribution.png"
        if cd_path.exists():
            st.image(str(cd_path), width="stretch", caption="Distribusi 6 kelas AQI_Bucket pada 24.850 baris data valid.")
    with eda2:
        st.markdown("#### Korelasi Antar Polutan")
        ch_path = ASSETS_DIR / "correlation_heatmap.png"
        if ch_path.exists():
            st.image(str(ch_path), width="stretch", caption="Korelasi Spearman antar 12 fitur polutan lingkungan.")

    with st.expander("Ringkasan Missing Values Sebelum Imputasi & Median Data Latih"):
        miss_rows = []
        for f in FEATURES:
            miss_rows.append({
                "Fitur": f,
                "Satuan": POLLUTANT_META[f][1],
                "Jumlah Kosong": ds["missing_counts_before_imputation"][f],
                "Persentase Kosong (%)": ds["missing_pct_before_imputation"][f],
                "Median Data Latih": ds["train_medians"][f],
            })
        st.dataframe(pd.DataFrame(miss_rows), width="stretch", hide_index=True)

st.markdown("""
<div class="footer-note">
    <strong>AirGuard AI</strong> — Proyek Ujian Akhir Praktikum Pembelajaran Mesin 3 K (Tema: Nature)<br>
    M. Fajrul Falah Ar-riziq (NIM: 202510370110240) • Repository: <a href="https://github.com/Fajrulll/UAP_Mesin" target="_blank">github.com/Fajrulll/UAP_Mesin</a>
</div>
""", unsafe_allow_html=True)
