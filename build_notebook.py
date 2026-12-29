"""
Generate clean, well-documented Jupyter Notebook: notebooks/airguard_training.ipynb
mirroring train.py pipeline.
"""

from pathlib import Path
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent
NB_DIR = ROOT_DIR / "notebooks"
NB_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = NB_DIR / "airguard_training.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.14",
    },
}

cells = [
    nbf.v4.new_markdown_cell(
        "# AirGuard AI: Air Quality Level Classification Based on Environmental Pollutants Using MLP and XGBoost\n\n"
        "- **Author:** M. Fajrul Falah Ar-riziq (NIM: 202510370110240)\n"
        "- **Kelas & Tema:** Pembelajaran Mesin 3 K — Nature\n"
        "- **Dataset:** Kaggle — *Air Quality Data in India (2015–2020)* (`rohanrao/air-quality-data-in-india`, file `city_day.csv`)\n\n"
        "Notebook ini menjalankan alur lengkap secara *anti-leakage*:\n"
        "1. Pembersihan data (membuang `AQI`, `City`, `Date` dan hanya menghapus baris dengan target `AQI_Bucket` kosong).\n"
        "2. *Exploratory Data Analysis* (EDA) & penyimpanan visualisasi ke `assets/`.\n"
        "3. *Stratified Train/Test Split* 80%/20% **sebelum** imputasi & scaling.\n"
        "4. Imputasi median (`SimpleImputer`) dan standardisasi (`StandardScaler`) yang di-*fit* hanya pada data latih.\n"
        "5. Pelatihan & evaluasi **Model 1: MLP (TensorFlow/Keras)** dan **Model 2: XGBoost Classifier**.\n"
        "6. Penyimpanan model, preprocessor, `metrics.json`, dan grafik evaluasi."
    ),
    nbf.v4.new_code_cell(
        "import json\n"
        "import os\n"
        "import warnings\n"
        "from pathlib import Path\n\n"
        "os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'\n"
        "os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'\n"
        "warnings.filterwarnings('ignore')\n\n"
        "import joblib\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import seaborn as sns\n"
        "from sklearn.impute import SimpleImputer\n"
        "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import LabelEncoder, StandardScaler\n"
        "import tensorflow as tf\n"
        "from tensorflow import keras\n"
        "from tensorflow.keras import layers\n"
        "from xgboost import XGBClassifier\n\n"
        "RANDOM_STATE = 42\n"
        "np.random.seed(RANDOM_STATE)\n"
        "tf.random.set_seed(RANDOM_STATE)\n\n"
        "ROOT_DIR = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "DATA_PATH = ROOT_DIR / 'data' / 'city_day.csv'\n"
        "MODELS_DIR = ROOT_DIR / 'models'\n"
        "ASSETS_DIR = ROOT_DIR / 'assets'\n"
        "MODELS_DIR.mkdir(parents=True, exist_ok=True)\n"
        "ASSETS_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "FEATURES = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']\n"
        "TARGET = 'AQI_Bucket'\n"
        "DROP_COLS = ['AQI', 'City', 'Date']\n"
        "CLASSES = ['Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe']\n"
        "CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}\n"
        "print('TensorFlow:', tf.__version__, '| Root:', ROOT_DIR)"
    ),
    nbf.v4.new_markdown_cell("## 1. Load Data & Anti-Leakage Cleaning"),
    nbf.v4.new_code_cell(
        "df = pd.read_csv(DATA_PATH)\n"
        "print('Raw shape:', df.shape)\n\n"
        "# WAJIB hapus AQI, City, Date (mencegah data leakage)\n"
        "df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])\n\n"
        "# Hapus HANYA baris dengan target AQI_Bucket kosong (bukan df.dropna global)\n"
        "df = df.dropna(subset=[TARGET]).copy()\n"
        "df[TARGET] = df[TARGET].astype(str).str.strip()\n"
        "df = df[df[TARGET].isin(CLASSES)].reset_index(drop=True)\n"
        "print('Valid rows:', len(df))\n"
        "assert len(df) > 20000\n"
        "df[TARGET].value_counts().reindex(CLASSES)"
    ),
    nbf.v4.new_markdown_cell("## 2. Exploratory Data Analysis (EDA)"),
    nbf.v4.new_code_cell(
        "missing_df = pd.DataFrame({\n"
        "    'Missing Count': df[FEATURES].isna().sum(),\n"
        "    'Missing %': (df[FEATURES].isna().mean() * 100).round(2)\n"
        "})\n"
        "display(missing_df)"
    ),
    nbf.v4.new_code_cell(
        "aqi_colors = ['#2E7D32', '#7CB342', '#FBC02D', '#F57C00', '#D32F2F', '#7B1FA2']\n"
        "counts = df[TARGET].value_counts().reindex(CLASSES)\n"
        "fig, ax = plt.subplots(figsize=(9, 5))\n"
        "bars = ax.bar(CLASSES, counts.values, color=aqi_colors, edgecolor='#222', linewidth=0.5)\n"
        "for b, v in zip(bars, counts.values):\n"
        "    ax.text(b.get_x() + b.get_width()/2, v + 180, f'{v:,}\\n({v/counts.sum()*100:.1f}%)', ha='center', fontweight='bold')\n"
        "ax.set_title('Distribusi Kelas Kualitas Udara (AQI_Bucket)', fontweight='bold')\n"
        "ax.set_ylabel('Jumlah Sampel')\n"
        "plt.tight_layout()\n"
        "plt.savefig(ASSETS_DIR / 'class_distribution.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ),
    nbf.v4.new_code_cell(
        "corr = df[FEATURES].corr(method='spearman')\n"
        "fig, ax = plt.subplots(figsize=(10, 8))\n"
        "mask = np.triu(np.ones_like(corr, dtype=bool), k=1)\n"
        "sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='YlGn', vmin=-0.2, vmax=1.0, square=True, ax=ax)\n"
        "ax.set_title('Heatmap Korelasi Antar 12 Fitur Polutan (Spearman)', fontweight='bold')\n"
        "plt.tight_layout()\n"
        "plt.savefig(ASSETS_DIR / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell("## 3. Stratified Split (80/20), Median Imputation & StandardScaler"),
    nbf.v4.new_code_cell(
        "X = df[FEATURES].copy()\n"
        "y = df[TARGET].map(CLASS_TO_IDX).astype(int).values\n\n"
        "le = LabelEncoder()\n"
        "le.classes_ = np.array(CLASSES)\n\n"
        "# Split SEBELUM imputasi dan scaling\n"
        "X_train, X_test, y_train, y_test = train_test_split(\n"
        "    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE\n"
        ")\n\n"
        "imputer = SimpleImputer(strategy='median')\n"
        "X_train_imp = imputer.fit_transform(X_train)\n"
        "X_test_imp = imputer.transform(X_test)\n\n"
        "scaler = StandardScaler()\n"
        "X_train_scaled = scaler.fit_transform(X_train_imp)\n"
        "X_test_scaled = scaler.transform(X_test_imp)\n\n"
        "print(f'Train: {X_train_scaled.shape} | Test: {X_test_scaled.shape}')"
    ),
    nbf.v4.new_markdown_cell("## 4. Model 1 — Multilayer Perceptron (MLP / Keras)"),
    nbf.v4.new_code_cell(
        "mlp_model = keras.Sequential([\n"
        "    layers.Input(shape=(len(FEATURES),)),\n"
        "    layers.Dense(128, activation='relu'),\n"
        "    layers.BatchNormalization(),\n"
        "    layers.Dropout(0.3),\n"
        "    layers.Dense(64, activation='relu'),\n"
        "    layers.BatchNormalization(),\n"
        "    layers.Dropout(0.2),\n"
        "    layers.Dense(32, activation='relu'),\n"
        "    layers.Dense(len(CLASSES), activation='softmax'),\n"
        "])\n"
        "mlp_model.compile(\n"
        "    optimizer=keras.optimizers.Adam(learning_rate=1e-3),\n"
        "    loss='sparse_categorical_crossentropy',\n"
        "    metrics=['accuracy']\n"
        ")\n"
        "mlp_model.summary()"
    ),
    nbf.v4.new_code_cell(
        "callbacks = [\n"
        "    keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),\n"
        "    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, min_lr=1e-5, verbose=1),\n"
        "]\n"
        "history = mlp_model.fit(\n"
        "    X_train_scaled, y_train,\n"
        "    validation_split=0.15,\n"
        "    epochs=60,\n"
        "    batch_size=128,\n"
        "    callbacks=callbacks,\n"
        "    verbose=2\n"
        ")\n"
        "y_pred_mlp = np.argmax(mlp_model.predict(X_test_scaled, verbose=0), axis=1)\n"
        "print('MLP Test Accuracy:', round(accuracy_score(y_test, y_pred_mlp), 4))\n"
        "print(classification_report(y_test, y_pred_mlp, target_names=CLASSES))"
    ),
    nbf.v4.new_markdown_cell("## 5. Model 2 — XGBoost Classifier"),
    nbf.v4.new_code_cell(
        "xgb_model = XGBClassifier(\n"
        "    objective='multi:softprob',\n"
        "    num_class=len(CLASSES),\n"
        "    n_estimators=400,\n"
        "    max_depth=6,\n"
        "    learning_rate=0.05,\n"
        "    subsample=0.85,\n"
        "    colsample_bytree=0.85,\n"
        "    min_child_weight=3,\n"
        "    reg_alpha=0.1,\n"
        "    reg_lambda=1.0,\n"
        "    eval_metric='mlogloss',\n"
        "    random_state=RANDOM_STATE,\n"
        "    n_jobs=-1,\n"
        "    tree_method='hist',\n"
        ")\n"
        "xgb_model.fit(X_train_scaled, y_train, eval_set=[(X_test_scaled, y_test)], verbose=False)\n"
        "y_pred_xgb = np.argmax(xgb_model.predict_proba(X_test_scaled), axis=1)\n"
        "print('XGBoost Test Accuracy:', round(accuracy_score(y_test, y_pred_xgb), 4))\n"
        "print(classification_report(y_test, y_pred_xgb, target_names=CLASSES))"
    ),
    nbf.v4.new_markdown_cell("## 6. Simpan Artefak Model & Preprocessor"),
    nbf.v4.new_code_cell(
        "mlp_model.save(MODELS_DIR / 'mlp_model.keras')\n"
        "joblib.dump(xgb_model, MODELS_DIR / 'xgb_model.joblib')\n"
        "joblib.dump(imputer, MODELS_DIR / 'imputer.joblib')\n"
        "joblib.dump(scaler, MODELS_DIR / 'scaler.joblib')\n"
        "joblib.dump(le, MODELS_DIR / 'label_encoder.joblib')\n"
        "print('Semua artefak berhasil disimpan ke:', MODELS_DIR)"
    ),
]

nb["cells"] = cells
with open(OUT_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"[SAVED] {OUT_PATH}")
