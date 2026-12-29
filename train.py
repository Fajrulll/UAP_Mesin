"""
AirGuard AI — Training & Evaluation Pipeline
Author: M. Fajrul Falah Ar-riziq (NIM: 202510370110240)
Theme: Pembelajaran Mesin 3 K — Nature
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "city_day.csv"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
    "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
]
TARGET = "AQI_Bucket"
DROP_COLS = ["AQI", "City", "Date"]

# Fixed ordered classes (Good -> Severe)
CLASSES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}

# Color palette (Nature / AQI inspired)
AQI_COLORS = {
    "Good": "#2E7D32",
    "Satisfactory": "#7CB342",
    "Moderate": "#FBC02D",
    "Poor": "#F57C00",
    "Very Poor": "#D32F2F",
    "Severe": "#7B1FA2",
}
PALETTE_LIST = [AQI_COLORS[c] for c in CLASSES]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FAFCF9",
})


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load city_day.csv, drop leaky/non-feature columns, drop only missing target."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {path}")

    df = pd.read_csv(path)
    raw_rows = len(df)
    print(f"[INFO] Loaded raw dataset: {raw_rows:,} rows x {df.shape[1]} columns")

    # Drop City, Date, and AQI immediately to prevent data leakage
    existing_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=existing_drop)
    print(f"[INFO] Dropped columns (anti-leakage): {existing_drop}")

    # Drop ONLY rows where target AQI_Bucket is missing (DO NOT use global dropna)
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(str).str.strip()
    df = df[df[TARGET].isin(CLASSES)].copy()
    df = df.reset_index(drop=True)

    print(f"[INFO] Rows after dropping missing target only: {len(df):,} (removed {raw_rows - len(df):,})")
    assert len(df) > 20_000, f"Jumlah data ({len(df)}) harus > 20.000 baris!"
    return df


def save_eda_plots(df: pd.DataFrame) -> None:
    """Generate and save class_distribution.png and correlation_heatmap.png."""
    # 1. Class distribution
    counts = df[TARGET].value_counts().reindex(CLASSES)
    total = counts.sum()

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
    bars = ax.bar(CLASSES, counts.values, color=PALETTE_LIST, edgecolor="#222222", linewidth=0.5)
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.008,
            f"{val:,}\n({pct:.1f}%)",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#263238",
        )
    ax.set_title("Distribusi Kelas Kualitas Udara (AQI_Bucket)", fontsize=13.5, fontweight="bold", pad=14, color="#1B5E20")
    ax.set_xlabel("Kategori Kualitas Udara (AQI_Bucket)", fontsize=11, labelpad=8)
    ax.set_ylabel("Jumlah Sampel (Hari-Kota)", fontsize=11, labelpad=8)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] assets/class_distribution.png")

    # 2. Correlation heatmap (12 pollutant features)
    corr = df[FEATURES].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10.5, 8.2), dpi=150)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        vmin=-0.2,
        vmax=1.0,
        square=True,
        linewidths=0.6,
        linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.82, "label": "Korelasi Spearman"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title("Heatmap Korelasi Antar 12 Fitur Polutan (Spearman)", fontsize=13.5, fontweight="bold", pad=14, color="#1B5E20")
    plt.xticks(rotation=35, ha="right", fontsize=9.5)
    plt.yticks(rotation=0, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] assets/correlation_heatmap.png")


def build_mlp_model(input_dim: int = 12, num_classes: int = 6) -> keras.Model:
    """Build MLP architecture specified in PRD."""
    model = keras.Sequential([
        layers.Input(shape=(input_dim,), name="input_pollutants"),
        layers.Dense(128, activation="relu", name="dense_128"),
        layers.BatchNormalization(name="bn_1"),
        layers.Dropout(0.3, name="dropout_1"),
        layers.Dense(64, activation="relu", name="dense_64"),
        layers.BatchNormalization(name="bn_2"),
        layers.Dropout(0.2, name="dropout_2"),
        layers.Dense(32, activation="relu", name="dense_32"),
        layers.Dense(num_classes, activation="softmax", name="output_softmax"),
    ], name="AirGuard_MLP")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute overall and per-class evaluation metrics."""
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(round(accuracy_score(y_true, y_pred), 4)),
        "macro_f1": float(round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4)),
        "weighted_f1": float(round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4)),
        "macro_precision": float(round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4)),
        "weighted_precision": float(round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4)),
        "macro_recall": float(round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4)),
        "weighted_recall": float(round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4)),
        "classification_report": report_dict,
    }


def save_mlp_learning_curve(history: keras.callbacks.History) -> None:
    """Save mlp_learning_curve.png showing train vs val accuracy and loss."""
    hist = history.history
    epochs = range(1, len(hist["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=150)

    # Accuracy
    axes[0].plot(epochs, hist["accuracy"], label="Train Accuracy", color="#2E7D32", linewidth=2.2)
    axes[0].plot(epochs, hist["val_accuracy"], label="Validation Accuracy", color="#F57C00", linewidth=2.2, linestyle="--")
    axes[0].set_title("Kurva Akurasi MLP", fontsize=12.5, fontweight="bold", color="#1B5E20")
    axes[0].set_xlabel("Epoch", fontsize=10.5)
    axes[0].set_ylabel("Accuracy", fontsize=10.5)
    axes[0].legend(loc="lower right", frameon=True)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Loss
    axes[1].plot(epochs, hist["loss"], label="Train Loss", color="#2E7D32", linewidth=2.2)
    axes[1].plot(epochs, hist["val_loss"], label="Validation Loss", color="#D32F2F", linewidth=2.2, linestyle="--")
    axes[1].set_title("Kurva Loss MLP (Sparse Categorical Crossentropy)", fontsize=12.5, fontweight="bold", color="#1B5E20")
    axes[1].set_xlabel("Epoch", fontsize=10.5)
    axes[1].set_ylabel("Loss", fontsize=10.5)
    axes[1].legend(loc="upper right", frameon=True)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("Pembelajaran Model MLP (Deep Learning) — AirGuard AI", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "mlp_learning_curve.png", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] assets/mlp_learning_curve.png")


def save_confusion_matrix_comparison(y_test: np.ndarray, y_pred_mlp: np.ndarray, y_pred_xgb: np.ndarray) -> None:
    """Save side-by-side normalized confusion matrix comparison."""
    cm_mlp = confusion_matrix(y_test, y_pred_mlp, labels=list(range(len(CLASSES))))
    cm_xgb = confusion_matrix(y_test, y_pred_xgb, labels=list(range(len(CLASSES))))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)

    for ax, cm, title, cmap in [
        (axes[0], cm_mlp, "MLP (TensorFlow/Keras)", "Greens"),
        (axes[1], cm_xgb, "XGBoost Classifier", "YlGn"),
    ]:
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap=cmap,
            vmin=0,
            vmax=1,
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            linewidths=0.5,
            linecolor="#FFFFFF",
            cbar=False,
            annot_kws={"size": 8},
            ax=ax,
        )
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{title}\nAccuracy: {acc*100:.2f}%", fontsize=12, fontweight="bold", color="#1B5E20", pad=10)
        ax.set_xlabel("Prediksi", fontsize=10.5)
        ax.set_ylabel("Aktual", fontsize=10.5)
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Perbandingan Confusion Matrix (Data Uji 20%)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "confusion_matrix_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] assets/confusion_matrix_comparison.png")


def save_xgb_feature_importance(xgb_model: XGBClassifier) -> dict[str, float]:
    """Save feature_importance_xgb.png and return sorted importance dict."""
    importances = xgb_model.feature_importances_
    order = np.argsort(importances)
    sorted_features = [FEATURES[i] for i in order]
    sorted_vals = importances[order]

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=150)
    colors = plt.cm.YlGn(np.linspace(0.35, 0.9, len(sorted_features)))
    bars = ax.barh(sorted_features, sorted_vals, color=colors, edgecolor="#263238", linewidth=0.5)
    for bar, val in zip(bars, sorted_vals):
        ax.text(
            val + sorted_vals.max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center", ha="left", fontsize=9, fontweight="bold", color="#263238",
        )
    ax.set_title("Tingkat Kepentingan Fitur (Feature Importance) — XGBoost", fontsize=13, fontweight="bold", pad=12, color="#1B5E20")
    ax.set_xlabel("Gain Importance Score", fontsize=10.5)
    ax.set_ylabel("Fitur Polutan", fontsize=10.5)
    ax.set_xlim(0, sorted_vals.max() * 1.16)
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "feature_importance_xgb.png", bbox_inches="tight")
    plt.close(fig)
    print("[SAVED] assets/feature_importance_xgb.png")

    return {FEATURES[i]: float(round(importances[i], 6)) for i in np.argsort(importances)[::-1]}


def main() -> None:
    print("=" * 65)
    print("AirGuard AI — Training Pipeline (CPU Mode)")
    print("=" * 65)

    # 1. Load & clean data
    df = load_and_clean_data(DATA_PATH)
    missing_summary = {col: int(df[col].isna().sum()) for col in FEATURES}
    missing_pct = {col: round(df[col].isna().mean() * 100, 2) for col in FEATURES}
    print("[INFO] Missing values per pollutant feature (before imputation):")
    for col in FEATURES:
        print(f"   - {col:8s}: {missing_summary[col]:6,d} ({missing_pct[col]:5.2f}%)")

    # 2. Save EDA plots
    save_eda_plots(df)

    # 3. Prepare X, y with FIXED class ordering
    X = df[FEATURES].copy()
    y = df[TARGET].map(CLASS_TO_IDX).astype(int).values

    le = LabelEncoder()
    le.classes_ = np.array(CLASSES)

    # 4. Stratified 80/20 split BEFORE imputation and scaling (ANTI-LEAKAGE)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[INFO] Stratified split -> Train: {len(X_train):,} | Test: {len(X_test):,}")

    # 5. Imputation (fit ONLY on train)
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    train_medians = {col: float(round(val, 4)) for col, val in zip(FEATURES, imputer.statistics_)}

    # 6. Scaling (fit ONLY on train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    # Save preprocessors
    joblib.dump(imputer, MODELS_DIR / "imputer.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(le, MODELS_DIR / "label_encoder.joblib")
    print("[SAVED] models/imputer.joblib, scaler.joblib, label_encoder.joblib")

    # 7. Train Model 1 — MLP (TensorFlow/Keras)
    print("\n--- Training Model 1: MLP (TensorFlow/Keras) ---")
    mlp_model = build_mlp_model(input_dim=len(FEATURES), num_classes=len(CLASSES))
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]
    history = mlp_model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.15,
        epochs=60,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )
    mlp_model.save(MODELS_DIR / "mlp_model.keras")
    print("[SAVED] models/mlp_model.keras")

    y_prob_mlp = mlp_model.predict(X_test_scaled, verbose=0)
    y_pred_mlp = np.argmax(y_prob_mlp, axis=1)
    mlp_metrics = compute_metrics(y_test, y_pred_mlp)
    mlp_metrics["epochs_trained"] = len(history.history["loss"])
    mlp_metrics["best_val_accuracy"] = float(round(max(history.history["val_accuracy"]), 4))
    mlp_metrics["best_val_loss"] = float(round(min(history.history["val_loss"]), 4))
    print(f"[MLP TEST] Accuracy: {mlp_metrics['accuracy']:.4f} | Macro F1: {mlp_metrics['macro_f1']:.4f} | Weighted F1: {mlp_metrics['weighted_f1']:.4f}")

    # 8. Train Model 2 — XGBoost Classifier
    print("\n--- Training Model 2: XGBoost Classifier ---")
    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=len(CLASSES),
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_model.fit(
        X_train_scaled,
        y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False,
    )
    joblib.dump(xgb_model, MODELS_DIR / "xgb_model.joblib")
    print("[SAVED] models/xgb_model.joblib")

    y_prob_xgb = xgb_model.predict_proba(X_test_scaled)
    y_pred_xgb = np.argmax(y_prob_xgb, axis=1)
    xgb_metrics = compute_metrics(y_test, y_pred_xgb)
    print(f"[XGB TEST] Accuracy: {xgb_metrics['accuracy']:.4f} | Macro F1: {xgb_metrics['macro_f1']:.4f} | Weighted F1: {xgb_metrics['weighted_f1']:.4f}")

    # 9. Save evaluation plots
    save_mlp_learning_curve(history)
    save_confusion_matrix_comparison(y_test, y_pred_mlp, y_pred_xgb)
    feat_importance = save_xgb_feature_importance(xgb_model)

    # 10. Save metrics.json
    winner = "XGBoost" if xgb_metrics["accuracy"] >= mlp_metrics["accuracy"] else "MLP"
    metrics_payload = {
        "dataset": {
            "source": "Kaggle — rohanrao/air-quality-data-in-india (city_day.csv)",
            "total_valid_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features": FEATURES,
            "dropped_columns": DROP_COLS,
            "classes": CLASSES,
            "class_counts": {c: int((df[TARGET] == c).sum()) for c in CLASSES},
            "missing_counts_before_imputation": missing_summary,
            "missing_pct_before_imputation": missing_pct,
            "train_medians": train_medians,
        },
        "models": {
            "mlp": mlp_metrics,
            "xgboost": xgb_metrics,
        },
        "feature_importance_xgb": feat_importance,
        "best_model": winner,
        "versions": {
            "tensorflow": tf.__version__,
            "xgboost": __import__("xgboost").__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)
    print("[SAVED] models/metrics.json")

    print("\n" + "=" * 65)
    print(f"DONE! Best model on test set: {winner}")
    print("=" * 65)


if __name__ == "__main__":
    main()
