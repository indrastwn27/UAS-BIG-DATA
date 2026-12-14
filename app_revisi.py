import os
import glob
import inspect
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix
)

# ==============================================================
# KONFIGURASI HALAMAN & CUSTOM CSS (ADAPTIF DARK / LIGHT MODE)
# ==============================================================
st.set_page_config(
    page_title="Early Warning System PM2.5 Kubu Raya (H+1)",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Hero Banner (tetap kontras di mode gelap maupun terang) */
.hero-banner {
    background: linear-gradient(135deg, #0F2027 0%, #203A43 50%, #2C5364 100%);
    padding: 2rem 2.2rem;
    border-radius: 16px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.18);
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-bottom: 0.7rem;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    margin: 0 0 0.4rem 0;
    line-height: 1.25;
}
.hero-subtitle {
    font-size: 0.96rem;
    color: #D9E6EC;
    margin: 0;
}

/* Custom Metric Card — Adaptif Dark & Light */
.metric-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.2);
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    border-top: 4px solid #2C5364;
    margin-bottom: 1rem;
}
.metric-label {
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.72;
    margin-bottom: 0.35rem;
}
.metric-value {
    font-size: 1.55rem;
    font-weight: 800;
    color: var(--text-color);
    margin: 0;
}
.metric-sub {
    font-size: 0.76rem;
    color: var(--text-color);
    opacity: 0.55;
    margin-top: 0.25rem;
}

/* Styling Tabs — Adaptif Dark & Light */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: var(--secondary-background-color);
    padding: 6px;
    border-radius: 12px;
    border: 1px solid rgba(128, 128, 128, 0.18);
}
.stTabs [data-baseweb="tab"] {
    height: 44px;
    border-radius: 8px;
    padding: 0 18px;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.75;
}
.stTabs [aria-selected="true"] {
    background-color: var(--background-color) !important;
    color: var(--text-color) !important;
    opacity: 1 !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.12);
}

/* Prediction Result Card — Adaptif Dark & Light */
.pred-card {
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
    border: 1px solid rgba(128, 128, 128, 0.2);
    color: var(--text-color);
}
.pred-title {
    font-size: 0.85rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    opacity: 0.75;
    margin-bottom: 0.3rem;
}
.pred-class {
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0 0 0.5rem 0;
}
.pred-conf {
    font-size: 0.9rem;
    font-weight: 600;
    opacity: 0.9;
}

/* Legend Pill di Sidebar — Adaptif Dark & Light */
.legend-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.45rem 0.7rem;
    border-radius: 8px;
    margin-bottom: 0.4rem;
    font-size: 0.82rem;
    font-weight: 600;
    color: var(--text-color);
}
</style>
""", unsafe_allow_html=True)


# ==============================================================
# KONSTANTA
# ==============================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    NAMA_SCRIPT = os.path.basename(__file__)
except NameError:
    BASE_DIR = os.getcwd()
    NAMA_SCRIPT = "app.py"

FILE_H1 = "Dataset_Kubu_Raya_PM25_H1_Normalized.xlsx"
POLA_FILE_FINAL = "Dataset_Kubu_Raya_PM25_Final_Normalized*.xlsx"

FEATURE_COLS = [
    'temperature_2m_mean (°C)',
    'temperature_2m_max (°C)',
    'temperature_2m_min (°C)',
    'wind_speed_10m_max (km/h)',
    'wind_direction_10m_dominant (°)',
    'sunshine_duration (s)',
    'precipitation_sum (mm)',
    'relative_humidity_2m_mean (%)',
    'wind_speed_10m_mean (km/h)',
    'pm25_hari_ini'
]

WEATHER_COLS = [c for c in FEATURE_COLS if c != 'pm25_hari_ini']
CLASS_NAMES = ["Baik", "Sedang", "Tidak Sehat", "Sangat Tidak Sehat / Berbahaya"]
SEVERITY_RANK = {nama: idx for idx, nama in enumerate(CLASS_NAMES)}
NAMA_BASELINE = "Persistence (baseline)"
WARNA_MODEL = {NAMA_BASELINE: "#94A3B8", "XGBoost": "#2563EB", "MLP": "#F97316"}

BULAN_ID = [
    "", "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember"
]
BULAN_ID_SINGKAT = [
    "", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des"
]

STATUS_STYLE = {
    "Baik": {"bg": "rgba(16, 185, 129, 0.14)", "border": "#10B981", "icon": "✅"},
    "Sedang": {"bg": "rgba(245, 158, 11, 0.14)", "border": "#F59E0B", "icon": "⚠️"},
    "Tidak Sehat": {"bg": "rgba(249, 115, 22, 0.15)", "border": "#F97316", "icon": "😷"},
    "Sangat Tidak Sehat / Berbahaya": {"bg": "rgba(239, 68, 68, 0.15)", "border": "#EF4444", "icon": "🚨"}
}

# 8 arah mata angin lengkap (0° - 315°)
ARAH_ANGIN_MAP = {
    "Utara (0°)": 0,
    "Timur Laut (45°)": 45,
    "Timur (90°)": 90,
    "Tenggara (135° - Musim Kemarau)": 135,
    "Selatan (180° - Dominan Kemarau/Asap)": 180,
    "Barat Daya (225° - Peralihan/Hujan)": 225,
    "Barat (270°)": 270,
    "Barat Laut (315°)": 315,
}

# Preset skenario cepat berbasis median historis Kubu Raya
SKENARIO_PRESETS = {
    "☀️ Panas Terik & Kering (Tidak Hujan)": {
        "id": "panas_kering",
        "t_mean": 29.0, "t_max": 34.0, "t_min": 24.5,
        "rh": 74, "precip": 0.0, "sun_jam": 10.5, "pm25": 110.0,
        "arah": "Selatan (180° - Dominan Kemarau/Asap)",
        "w_max": 18.0, "w_mean": 10.5,
    },
    "⛅ Cerah Berawan / Normal": {
        "id": "cerah_normal",
        "t_mean": 27.8, "t_max": 32.0, "t_min": 24.0,
        "rh": 82, "precip": 2.0, "sun_jam": 7.5, "pm25": 55.0,
        "arah": "Tenggara (135° - Musim Kemarau)",
        "w_max": 11.5, "w_mean": 6.0,
    },
    "🌧️ Hujan / Mendung Lembap": {
        "id": "hujan_lembap",
        "t_mean": 26.2, "t_max": 29.5, "t_min": 23.5,
        "rh": 92, "precip": 18.0, "sun_jam": 3.0, "pm25": 30.0,
        "arah": "Barat Daya (225° - Peralihan/Hujan)",
        "w_max": 12.5, "w_mean": 5.5,
    },
    "🌫️ Hari Ini Sudah Terasa Kabut Asap Pekat": {
        "id": "kabut_pekat",
        "t_mean": 29.5, "t_max": 34.5, "t_min": 25.0,
        "rh": 70, "precip": 0.0, "sun_jam": 11.0, "pm25": 220.0,
        "arah": "Selatan (180° - Dominan Kemarau/Asap)",
        "w_max": 13.5, "w_mean": 7.0,
    },
}


# ==============================================================
# KOMPATIBILITAS VERSI STREAMLIT
# ==============================================================
def _mendukung_stretch():
    """True bila Streamlit memiliki parameter `width` eksplisit pada st.plotly_chart."""
    try:
        return "width" in inspect.signature(st.plotly_chart).parameters
    except Exception:
        return False


LEBAR_PENUH = {"width": "stretch"} if _mendukung_stretch() else {"use_container_width": True}


# ==============================================================
# FUNGSI BANTU FORMAT TANGGAL, DATA & MODEL
# ==============================================================
def format_tanggal_id(dt):
    return f"{dt.day:02d} {BULAN_ID_SINGKAT[dt.month]} {dt.year}"


def format_rentang_bulan_id(dt_awal, dt_akhir):
    if dt_awal.year == dt_akhir.year:
        if dt_awal.month == dt_akhir.month:
            return f"{BULAN_ID[dt_awal.month]} {dt_awal.year}"
        return f"{BULAN_ID[dt_awal.month]}–{BULAN_ID[dt_akhir.month]} {dt_awal.year}"
    return f"{BULAN_ID[dt_awal.month]} {dt_awal.year}–{BULAN_ID[dt_akhir.month]} {dt_akhir.year}"


def kategori_dari_indeks(v):
    """Kategori 4 kelas dari indeks AQI PM2.5 (sama dengan notebook)."""
    if v <= 50:
        return 0
    if v <= 100:
        return 1
    if v <= 200:
        return 2
    return 3


def cari_dataset():
    """Prioritas: file H+1 hasil notebook. Cadangan: file 'Final' (data hari yang sama)."""
    p_h1 = os.path.join(BASE_DIR, FILE_H1)
    if os.path.exists(p_h1):
        return p_h1, "h1"
    kandidat = sorted(glob.glob(os.path.join(BASE_DIR, POLA_FILE_FINAL)))
    if kandidat:
        return kandidat[0], "final"
    return None, None


def turunkan_h1(df_final):
    """Membentuk pasangan data H -> H+1 dari file 'Final' dengan validasi selisih tepat 1 hari."""
    d = df_final.copy()
    d['date'] = pd.to_datetime(d['date'])
    d = d.sort_values('date').reset_index(drop=True)
    d['pm25_hari_ini'] = d['pm25'].astype(float)

    # Validasi selisih tanggal tepat 1 hari agar jeda tanggal tidak dianggap sebagai H+1
    selisih_hari = (d['date'].shift(-1) - d['date']).dt.days
    d['pm25_besok'] = np.where(selisih_hari == 1, d['pm25'].shift(-1), np.nan)

    d = d.dropna(subset=['pm25_besok']).reset_index(drop=True)
    d['Label_Besok_Encoded'] = d['pm25_besok'].apply(kategori_dari_indeks).astype(int)
    d['Kategori_Besok_H1'] = d['Label_Besok_Encoded'].map(lambda i: CLASS_NAMES[i])
    kolom = ['date'] + WEATHER_COLS + ['pm25_hari_ini', 'pm25_besok', 'Kategori_Besok_H1', 'Label_Besok_Encoded']
    return d[kolom]


def muat_dataframe(path, mode):
    xls = pd.ExcelFile(path)
    nama_sheet = "Data_Gabungan_Asli" if "Data_Gabungan_Asli" in xls.sheet_names else xls.sheet_names[0]
    df = pd.read_excel(xls, sheet_name=nama_sheet)
    df['date'] = pd.to_datetime(df['date'])
    if mode == "final":
        df = turunkan_h1(df)

    wajib = ['date'] + FEATURE_COLS + ['pm25_besok', 'Kategori_Besok_H1', 'Label_Besok_Encoded']
    hilang = [c for c in wajib if c not in df.columns]
    if hilang:
        raise ValueError(f"Kolom berikut tidak ditemukan di dataset: {hilang}")

    df = df.dropna(subset=wajib).sort_values('date').reset_index(drop=True)
    df['Label_Besok_Encoded'] = df['Label_Besok_Encoded'].astype(int)
    df['Label_Hari_Ini'] = df['pm25_hari_ini'].apply(kategori_dari_indeks)
    return df


def buat_model():
    xgb = XGBClassifier(
        n_estimators=120, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric='mlogloss'
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), activation='relu',
        solver='adam', alpha=0.01, max_iter=3000, random_state=42
    )
    return xgb, mlp


def skor(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average='weighted', zero_division=0),
        "Recall": recall_score(y_true, y_pred, average='weighted', zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


def latih_dan_uji(X_tr, X_te, y_tr):
    """Scaler hanya dilatih pada data latih (mencegah kebocoran data)."""
    sc = MinMaxScaler()
    a = sc.fit_transform(X_tr)
    b = sc.transform(X_te)
    xgb, mlp = buat_model()
    xgb.fit(a, y_tr)
    mlp.fit(a, y_tr)
    return xgb.predict(b), mlp.predict(b)


@st.cache_resource(show_spinner="Melatih model dan menjalankan tiga skema evaluasi …")
def jalankan_pipeline_h1(path, mode, _versi_file):
    """Melatih model langsung dari dataset sumber tunggal di dalam cache agar 100% sinkron
    antar ketiga skema evaluasi dan aman terhadap perbedaan versi pustaka pickle/joblib."""
    df = muat_dataframe(path, mode)
    X = df[FEATURE_COLS]
    y = df['Label_Besok_Encoded']

    # ---------- Skema 1: pembagian acak 80:20 (stratified) ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    xgb_model, mlp_model = buat_model()
    xgb_model.fit(X_train_scaled, y_train)
    mlp_model.fit(X_train_scaled, y_train)

    yp_xgb = xgb_model.predict(X_test_scaled)
    yprob_xgb = xgb_model.predict_proba(X_test_scaled)
    yp_mlp = mlp_model.predict(X_test_scaled)
    yprob_mlp = mlp_model.predict_proba(X_test_scaled)
    yp_base = df.loc[X_test.index, 'Label_Hari_Ini']

    df_pred_sample = pd.DataFrame({
        "Tanggal (Hari Ini)": df.loc[X_test.index, 'date'].dt.strftime('%Y-%m-%d').values,
        "Aktual Besok (H+1)": [CLASS_NAMES[i] for i in y_test],
        "Prediksi XGBoost (H+1)": [CLASS_NAMES[i] for i in yp_xgb],
        "Prediksi MLP (H+1)": [CLASS_NAMES[i] for i in yp_mlp],
        "Baseline Persistence": [CLASS_NAMES[i] for i in yp_base],
    })

    y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
    results = {}
    for nama, model, yp, yprob in [
        ("XGBoost", xgb_model, yp_xgb, yprob_xgb),
        ("MLP", mlp_model, yp_mlp, yprob_mlp)
    ]:
        fpr, tpr, _ = roc_curve(y_test_bin.ravel(), yprob.ravel())
        hasil = skor(y_test, yp)
        hasil.update({
            "model": model,
            "ROC-AUC (Weighted OvR)": roc_auc_score(y_test, yprob, multi_class='ovr', average='weighted'),
            "cm": confusion_matrix(y_test, yp, labels=[0, 1, 2, 3]),
            "fpr": fpr, "tpr": tpr, "micro_auc": auc(fpr, tpr)
        })
        if nama == "MLP":
            hasil["n_iter"] = int(model.n_iter_)
            hasil["max_iter"] = int(model.max_iter)
            hasil["converged"] = bool(model.n_iter_ < model.max_iter)
        results[nama] = hasil

    baseline_acak = skor(y_test, yp_base)
    baseline_acak["ROC-AUC (Weighted OvR)"] = np.nan

    # ---------- Skema 2: pembagian kronologis 80:20 ----------
    k = int(len(df) * 0.8)
    tr, te = df.iloc[:k], df.iloc[k:]
    yk_x, yk_m = latih_dan_uji(tr[FEATURE_COLS], te[FEATURE_COLS], tr['Label_Besok_Encoded'])
    yt_k = te['Label_Besok_Encoded']

    # ---------- Skema 3: repeated stratified 5-fold x 3 ----------
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
    lipat = {NAMA_BASELINE: [], "XGBoost": [], "MLP": []}
    for idx_tr, idx_te in rskf.split(X, y):
        yp_x, yp_m = latih_dan_uji(X.iloc[idx_tr], X.iloc[idx_te], y.iloc[idx_tr])
        y_te = y.iloc[idx_te]
        lipat["XGBoost"].append(skor(y_te, yp_x))
        lipat["MLP"].append(skor(y_te, yp_m))
        lipat[NAMA_BASELINE].append(skor(y_te, df['Label_Hari_Ini'].iloc[idx_te]))

    cv = {}
    for nama, daftar in lipat.items():
        d = pd.DataFrame(daftar)
        cv[nama] = {
            "Accuracy_mean": d["Accuracy"].mean(), "Accuracy_std": d["Accuracy"].std(),
            "F1_mean": d["F1-Score"].mean(), "F1_std": d["F1-Score"].std(),
        }

    eval_skema = {
        "acak": {
            NAMA_BASELINE: baseline_acak,
            "XGBoost": results["XGBoost"],
            "MLP": results["MLP"],
        },
        "kronologis": {
            NAMA_BASELINE: skor(yt_k, te['Label_Hari_Ini']),
            "XGBoost": skor(yt_k, yk_x),
            "MLP": skor(yt_k, yk_m),
        },
        "cv": cv,
    }

    dist_uji_kr = te['Kategori_Besok_H1'].value_counts().to_dict()
    baik_sedang_kr = dist_uji_kr.get("Baik", 0) + dist_uji_kr.get("Sedang", 0)

    info_split = {
        "n_latih_acak": len(X_train), "n_uji_acak": len(X_test),
        "n_latih_kr": len(tr), "n_uji_kr": len(te),
        "kr_latih": (tr['date'].iloc[0], tr['date'].iloc[-1]),
        "kr_uji": (te['date'].iloc[0], te['date'].iloc[-1]),
        "baik_sedang_kr": baik_sedang_kr,
    }
    return df, scaler, results, df_pred_sample, eval_skema, info_split


def style_plotly(fig):
    fig.update_layout(
        font_family="Plus Jakarta Sans",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20),
        title_font=dict(size=15)
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.2)")
    return fig


def tampil_chart(fig):
    st.plotly_chart(style_plotly(fig), **LEBAR_PENUH)


def metric_card(label, value, sub, accent="#2C5364"):
    st.markdown(f"""
    <div class="metric-card" style="border-top-color: {accent};">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)


def verdict(selisih, batas):
    if selisih > batas:
        return "lebih tinggi dan **melampaui** simpangan baku"
    if selisih < -batas:
        return "lebih rendah dan **melampaui** simpangan baku"
    return "**berada dalam** rentang simpangan baku (belum bermakna)"


def narasi_evaluasi(es, info_split):
    baris = []
    for judul, kunci in [("Pembagian acak", "acak"), ("Pembagian kronologis", "kronologis")]:
        p = es[kunci][NAMA_BASELINE]["Accuracy"] * 100
        x = es[kunci]["XGBoost"]["Accuracy"] * 100
        m = es[kunci]["MLP"]["Accuracy"] * 100
        baris.append(f"- **{judul}:** baseline {p:.1f}% · XGBoost {x:.1f}% · MLP {m:.1f}%")

    cv = es["cv"]
    mp, sp = cv[NAMA_BASELINE]["Accuracy_mean"], cv[NAMA_BASELINE]["Accuracy_std"]
    mx, sx = cv["XGBoost"]["Accuracy_mean"], cv["XGBoost"]["Accuracy_std"]
    mm, sm = cv["MLP"]["Accuracy_mean"], cv["MLP"]["Accuracy_std"]
    baris.append(
        f"- **Cross-validation:** baseline {mp*100:.1f}% ± {sp*100:.1f} · "
        f"XGBoost {mx*100:.1f}% ± {sx*100:.1f} · MLP {mm*100:.1f}% ± {sm*100:.1f}"
    )
    baris.append(
        f"- XGBoost terhadap baseline (CV): selisih {(mx-mp)*100:+.1f} poin, "
        f"{verdict(mx - mp, max(sx, sp))}."
    )
    baris.append(
        f"- XGBoost terhadap MLP (CV): selisih {(mx-mm)*100:+.1f} poin, "
        f"{verdict(mx - mm, max(sx, sm))}."
    )
    baris.append(
        f"- **Catatan pergeseran musim (kronologis):** Penurunan akurasi pada split kronologis "
        f"dipicu *seasonal shift* — data latih didominasi puncak kemarau/kabut asap, sementara "
        f"{info_split['baik_sedang_kr']} dari {info_split['n_uji_kr']} hari uji akhir memasuki "
        f"peralihan musim hujan (kelas Baik/Sedang)."
    )
    return "\n".join(baris)


# ==============================================================
# MUAT DATA & MODEL
# ==============================================================
path_data, mode_data = cari_dataset()
if path_data is None:
    st.error(
        f"File dataset tidak ditemukan. Letakkan **{FILE_H1}** (hasil notebook H+1) "
        f"di folder yang sama dengan `{NAMA_SCRIPT}`."
    )
    st.stop()

try:
    df_raw, scaler, results, df_pred_sample, eval_skema, info_split = jalankan_pipeline_h1(
        path_data, mode_data, os.path.getmtime(path_data)
    )
except Exception as e:
    st.error(f"Gagal memuat data atau melatih model: {e}")
    st.stop()

tgl_awal = df_raw['date'].min()
tgl_akhir = df_raw['date'].max()
PERIODE_SINGKAT = f"{format_tanggal_id(tgl_awal)} – {format_tanggal_id(tgl_akhir)}"
PERIODE_BULAN = format_rentang_bulan_id(tgl_awal, tgl_akhir)

# ==============================================================
# SIDEBAR
# ==============================================================
with st.sidebar:
    st.markdown("### 🌫️ Kubu Raya EWS")
    st.caption("Prototipe sistem peringatan dini kategori PM2.5 H+1 berbasis machine learning.")
    st.divider()

    st.markdown("#### 📌 Ringkasan (Pembagian Acak 80:20)")
    st.write(f"**Akurasi XGBoost:** `{results['XGBoost']['Accuracy']*100:.2f}%`")
    st.write(f"**Akurasi MLP:** `{results['MLP']['Accuracy']*100:.2f}%`")
    st.write(f"**Akurasi Baseline:** `{eval_skema['acak'][NAMA_BASELINE]['Accuracy']*100:.2f}%`")
    st.write(f"**Total Pasangan Data:** `{len(df_raw)} Hari`")
    st.write(f"**Periode:** `{PERIODE_SINGKAT}`")
    st.divider()

    st.markdown("#### 🎨 Legenda Kategori (Indeks AQI PM2.5)")
    legends = [
        ("Baik", "0 – 50", "rgba(16, 185, 129, 0.16)", "#10B981"),
        ("Sedang", "51 – 100", "rgba(245, 158, 11, 0.16)", "#F59E0B"),
        ("Tidak Sehat", "101 – 200", "rgba(249, 115, 22, 0.16)", "#F97316"),
        ("Sangat Tidak Sehat / Berbahaya", "> 200", "rgba(239, 68, 68, 0.16)", "#EF4444"),
    ]
    for nama, rentang, bg, border in legends:
        st.markdown(
            f'<div class="legend-item" style="background:{bg}; border-left: 4px solid {border};">'
            f'<span>{nama}</span><span>{rentang}</span></div>',
            unsafe_allow_html=True
        )
    st.caption(
        "Skala US EPA AQI. Kelas *Tidak Sehat* menggabungkan kategori USG dan Unhealthy; "
        "kelas *Sangat Tidak Sehat / Berbahaya* menggabungkan Very Unhealthy dan Hazardous."
    )
    st.caption("Sumber data: Open-Meteo (cuaca) dan aqicn.org (indeks PM2.5 Stasiun Supadio).")

# ==============================================================
# HERO BANNER
# ==============================================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">EARLY WARNING SYSTEM • H+1 FORECASTING</div>
    <div class="hero-title">Prediksi Kategori PM2.5 Kabut Asap Kubu Raya</div>
    <div class="hero-subtitle">
        Perbandingan <b>XGBoost</b> dan <b>Multi-Layer Perceptron (MLP)</b> terhadap
        <b>baseline persistence</b> untuk memprediksi kategori kualitas udara besok (H+1)
        berdasarkan kondisi cuaca dan indeks PM2.5 hari ini.
    </div>
</div>
""", unsafe_allow_html=True)

if mode_data == "final":
    st.warning(
        f"File **{FILE_H1}** tidak ditemukan, sehingga pasangan data H → H+1 dibentuk dari "
        f"`{os.path.basename(path_data)}` dengan menggeser PM2.5 satu hari ({len(df_raw)} pasangan). "
        f"Untuk angka yang sama persis dengan laporan (178 pasangan), letakkan file **{FILE_H1}** "
        f"di folder yang sama dengan `{NAMA_SCRIPT}`."
    )

tab1, tab2, tab3 = st.tabs([
    "📊 Eksplorasi Data & Korelasi",
    "⚖️ Evaluasi Model, Baseline & Feature Importance",
    "🔮 Simulasi Prediksi Besok (H+1)"
])

# ==============================================================
# TAB 1: EKSPLORASI DATA & KORELASI
# ==============================================================
with tab1:
    puncak = df_raw['pm25_hari_ini'].max()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Pasangan Data", f"{len(df_raw)} Hari", f"Pasangan H → H+1 ({PERIODE_BULAN})", "#2563EB")
    with c2:
        metric_card("Rata-rata Indeks PM2.5", f"{df_raw['pm25_hari_ini'].mean():.1f}", "Indeks AQI harian Stasiun Supadio", "#0891B2")
    with c3:
        metric_card("Puncak Tertinggi", f"{puncak:.0f}", CLASS_NAMES[kategori_dari_indeks(puncak)], "#DC2626")
    with c4:
        metric_card("Hari Besok > 100", f"{(df_raw['pm25_besok'] > 100).sum()} Hari", "Tidak Sehat s.d. Berbahaya", "#EA580C")

    fig_line = px.area(
        df_raw, x='date', y='pm25_hari_ini',
        title=f"Fluktuasi Harian Indeks PM2.5 Stasiun Supadio Kubu Raya ({PERIODE_BULAN})",
        labels={'date': 'Tanggal', 'pm25_hari_ini': 'Indeks PM2.5 (AQI)'},
        color_discrete_sequence=["#0284C7"]
    )
    fig_line.add_hline(y=100, line_dash="dash", line_color="#F97316", annotation_text="Batas Tidak Sehat (100)")
    fig_line.add_hline(y=200, line_dash="dash", line_color="#EF4444", annotation_text="Batas Sangat Tidak Sehat (200)")
    fig_line.update_layout(hovermode="x unified")
    tampil_chart(fig_line)

    col_a, col_b = st.columns([1, 1.15])
    with col_a:
        dist_df = df_raw['Kategori_Besok_H1'].value_counts().reindex(CLASS_NAMES).fillna(0).reset_index()
        dist_df.columns = ['Kategori Besok (H+1)', 'Jumlah Hari']
        fig_bar = px.bar(
            dist_df, x='Kategori Besok (H+1)', y='Jumlah Hari', color='Kategori Besok (H+1)',
            title="Distribusi Kategori PM2.5 Besok (H+1)",
            color_discrete_sequence=['#10B981', '#F59E0B', '#F97316', '#EF4444'],
            text='Jumlah Hari'
        )
        fig_bar.update_traces(textposition='outside')
        fig_bar.update_layout(showlegend=False)
        tampil_chart(fig_bar)
    with col_b:
        st.markdown("##### 📄 Sampel Data Gabungan (H → H+1)")
        st.dataframe(
            df_raw[['date', 'pm25_hari_ini', 'pm25_besok', 'Kategori_Besok_H1',
                    'precipitation_sum (mm)', 'temperature_2m_max (°C)']].head(10),
            height=350, **LEBAR_PENUH
        )

    st.divider()
    corr_matrix = df_raw[FEATURE_COLS + ['pm25_besok']].corr().round(2)
    fig_corr = px.imshow(
        corr_matrix, text_auto=True, color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
        title="Matriks Korelasi Pearson: Variabel Hari Ini vs Indeks PM2.5 Besok (H+1)"
    )
    tampil_chart(fig_corr)

# ==============================================================
# TAB 2: EVALUASI, BASELINE & FEATURE IMPORTANCE
# ==============================================================
with tab2:
    metrik = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC (Weighted OvR)"]
    skema_acak = eval_skema["acak"]
    comp_df = pd.DataFrame({
        "Metrik": metrik,
        NAMA_BASELINE: [skema_acak[NAMA_BASELINE].get(m, np.nan) for m in metrik],
        "XGBoost": [skema_acak["XGBoost"][m] for m in metrik],
        "MLP": [skema_acak["MLP"][m] for m in metrik],
    })

    # Format eksplisit ke string agar tanda "–" tidak berubah menjadi "None" di Streamlit
    comp_df_tampil = comp_df.copy()
    for kol in [NAMA_BASELINE, "XGBoost", "MLP"]:
        comp_df_tampil[kol] = comp_df_tampil[kol].apply(
            lambda v: f"{v:.4f}" if pd.notna(v) else "–"
        )

    st.markdown("### 1️⃣ Pembagian Acak 80:20")
    st.caption(
        f"Data latih {info_split['n_latih_acak']} hari · data uji {info_split['n_uji_acak']} hari "
        "(stratified, random_state=42). ROC-AUC pada tabel menggunakan skema Weighted One-vs-Rest (OvR) "
        "dan tidak dihitung untuk baseline karena baseline tidak menghasilkan probabilitas kelas."
    )
    t2_c1, t2_c2 = st.columns([1.05, 1.35])
    with t2_c1:
        st.dataframe(comp_df_tampil, hide_index=True, **LEBAR_PENUH)
    with t2_c2:
        fig_comp = go.Figure()
        label_sumbu = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC (W-OvR)"]
        for nama in [NAMA_BASELINE, "XGBoost", "MLP"]:
            nilai = comp_df[nama].astype(float)
            fig_comp.add_trace(go.Bar(
                name=nama,
                x=label_sumbu,
                y=nilai,
                marker_color=WARNA_MODEL[nama],
                text=[f"{v:.2f}" if pd.notna(v) else "" for v in nilai],
                textposition='outside',
                textangle=0,
                cliponaxis=False,
                hovertemplate="%{x}: <b>%{y:.4f}</b><extra>%{fullData.name}</extra>",
            ))
        fig_comp.update_layout(
            barmode='group',
            bargap=0.22,
            bargroupgap=0.06,
            title="Perbandingan Metrik (Pembagian Acak)",
            yaxis_range=[0, 1.15],
            margin=dict(l=20, r=20, t=78, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        tampil_chart(fig_comp)

    st.divider()
    st.markdown("### 2️⃣ Perbandingan Tiga Skema Evaluasi")
    st.caption(
        f"Kronologis: latih {format_tanggal_id(info_split['kr_latih'][0])}–{format_tanggal_id(info_split['kr_latih'][1])} "
        f"({info_split['n_latih_kr']} hari), uji {format_tanggal_id(info_split['kr_uji'][0])}–{format_tanggal_id(info_split['kr_uji'][1])} "
        f"({info_split['n_uji_kr']} hari). Cross-validation: stratified 5-fold dengan 3 pengulangan."
    )

    def teks_skema(kunci, nama, metrik_nama="Accuracy"):
        if kunci == "cv":
            kunci_m = "Accuracy" if metrik_nama == "Accuracy" else "F1"
            d = eval_skema["cv"][nama]
            return f"{d[kunci_m + '_mean']*100:.2f}% ± {d[kunci_m + '_std']*100:.2f}"
        return f"{eval_skema[kunci][nama][metrik_nama]*100:.2f}%"

    daftar_skema = [("Pembagian acak 80:20", "acak"), ("Pembagian kronologis 80:20", "kronologis"),
                    ("CV 5-fold × 3 (rata-rata ± std)", "cv")]
    tabel_acc = pd.DataFrame({
        "Skema": [s for s, _ in daftar_skema],
        **{nama: [teks_skema(k, nama) for _, k in daftar_skema]
           for nama in [NAMA_BASELINE, "XGBoost", "MLP"]}
    })
    st.dataframe(tabel_acc, hide_index=True, **LEBAR_PENUH)

    fig_skema = go.Figure()
    for nama in [NAMA_BASELINE, "XGBoost", "MLP"]:
        nilai = [
            eval_skema["acak"][nama]["Accuracy"],
            eval_skema["kronologis"][nama]["Accuracy"],
            eval_skema["cv"][nama]["Accuracy_mean"],
        ]
        galat = [0, 0, eval_skema["cv"][nama]["Accuracy_std"]]
        fig_skema.add_trace(go.Bar(
            name=nama,
            x=[s for s, _ in daftar_skema],
            y=nilai,
            marker_color=WARNA_MODEL[nama],
            error_y=dict(type="data", array=galat, visible=True),
            text=[f"{v:.2f}" for v in nilai],
            textposition='inside',
            insidetextanchor='end',
            textfont=dict(color='white', size=11),
            hovertemplate="%{x}: <b>%{y:.4f}</b><extra>%{fullData.name}</extra>",
        ))
    fig_skema.update_layout(
        barmode='group',
        bargap=0.22,
        bargroupgap=0.06,
        title="Akurasi Berdasarkan Skema Evaluasi (batang galat = simpangan baku CV)",
        yaxis_range=[0, 1.05],
        margin=dict(l=20, r=20, t=78, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    tampil_chart(fig_skema)

    st.info("**Ringkasan otomatis dari hasil di atas**\n\n" + narasi_evaluasi(eval_skema, info_split))
    st.caption(
        "Perbandingan selisih dengan simpangan baku adalah patokan praktis, bukan uji statistik formal. "
        "Baseline persistence menebak kategori besok sama dengan kategori hari ini."
    )

    with st.expander("📋 F1-Score (weighted) pada tiga skema"):
        tabel_f1 = pd.DataFrame({
            "Skema": [s for s, _ in daftar_skema],
            **{nama: [teks_skema(k, nama, "F1-Score") for _, k in daftar_skema]
               for nama in [NAMA_BASELINE, "XGBoost", "MLP"]}
        })
        st.dataframe(tabel_f1, hide_index=True, **LEBAR_PENUH)

    st.divider()
    st.markdown("### 3️⃣ Confusion Matrix, Kurva ROC & Feature Importance (Pembagian Acak)")
    label_cm_x = ["Baik", "Sedang", "Tidak Sehat", "Sangat Tidak<br>Sehat / Berbahaya"]
    cm1, cm2 = st.columns(2)
    with cm1:
        fig_cm1 = px.imshow(
            results["XGBoost"]["cm"], text_auto=True, x=label_cm_x, y=CLASS_NAMES,
            color_continuous_scale="Blues",
            title=f"Confusion Matrix — XGBoost (Acc: {results['XGBoost']['Accuracy']*100:.2f}%)"
        )
        fig_cm1.update_xaxes(title="Prediksi Besok (H+1)", tickangle=0)
        fig_cm1.update_yaxes(title="Aktual Besok (H+1)")
        fig_cm1.update_layout(margin=dict(l=20, r=20, t=55, b=45))
        tampil_chart(fig_cm1)
    with cm2:
        fig_cm2 = px.imshow(
            results["MLP"]["cm"], text_auto=True, x=label_cm_x, y=CLASS_NAMES,
            color_continuous_scale="Oranges",
            title=f"Confusion Matrix — MLP (Acc: {results['MLP']['Accuracy']*100:.2f}%)"
        )
        fig_cm2.update_xaxes(title="Prediksi Besok (H+1)", tickangle=0)
        fig_cm2.update_yaxes(title="Aktual Besok (H+1)")
        fig_cm2.update_layout(margin=dict(l=20, r=20, t=55, b=45))
        tampil_chart(fig_cm2)

    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(
        x=results["XGBoost"]["fpr"], y=results["XGBoost"]["tpr"],
        mode='lines',
        name=(
            f"XGBoost H+1 (Micro-Avg AUC = {results['XGBoost']['micro_auc']:.4f} | "
            f"Weighted OvR = {results['XGBoost']['ROC-AUC (Weighted OvR)']:.4f})"
        ),
        line=dict(color=WARNA_MODEL["XGBoost"], width=3)
    ))
    fig_roc.add_trace(go.Scatter(
        x=results["MLP"]["fpr"], y=results["MLP"]["tpr"],
        mode='lines',
        name=(
            f"MLP H+1 (Micro-Avg AUC = {results['MLP']['micro_auc']:.4f} | "
            f"Weighted OvR = {results['MLP']['ROC-AUC (Weighted OvR)']:.4f})"
        ),
        line=dict(color=WARNA_MODEL["MLP"], width=3)
    ))
    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines', name='Random Guess (AUC = 0.50)',
        line=dict(color='#94A3B8', dash='dash')
    ))
    fig_roc.update_layout(
        title="Kurva ROC Multi-Class (One-vs-Rest — Micro-Average): XGBoost vs MLP",
        xaxis_title="False Positive Rate (FPR)",
        yaxis_title="True Positive Rate (TPR)"
    )
    tampil_chart(fig_roc)
    st.caption(
        "Catatan definisi ROC-AUC: Tabel pada Bagian 1 menampilkan **Weighted OvR ROC-AUC** "
        "(rata-rata AUC tiap kelas berbobot jumlah sampel), sedangkan garis kurva di atas dihitung "
        "dengan **Micro-Average OvR** (menggabungkan seluruh pasangan prediksi-kelas), sehingga nilainya sedikit berbeda."
    )

    st.divider()
    imp_series = pd.Series(results["XGBoost"]["model"].feature_importances_, index=FEATURE_COLS)
    weather_imp = (imp_series[WEATHER_COLS] / imp_series[WEATHER_COLS].sum() * 100).sort_values(ascending=True)

    f1_col, f2_col = st.columns(2)
    with f1_col:
        imp_all = imp_series.sort_values(ascending=True).rename_axis("Fitur").reset_index(name="Importance")
        fig_imp_all = px.bar(
            imp_all, x='Importance', y='Fitur', orientation='h',
            title="Feature Importance Keseluruhan Fitur (XGBoost)",
            color_discrete_sequence=['#2563EB']
        )
        fig_imp_all.update_traces(
            texttemplate="%{x:.3f}",
            textposition="outside",
            cliponaxis=False,
        )
        fig_imp_all.update_xaxes(range=[0, float(imp_all['Importance'].max()) * 1.22])
        tampil_chart(fig_imp_all)
    with f2_col:
        imp_w = weather_imp.rename_axis("Parameter Cuaca").reset_index(name="Kontribusi (%)")
        fig_imp_w = px.bar(
            imp_w, x='Kontribusi (%)', y='Parameter Cuaca', orientation='h',
            title="Kontribusi Relatif 9 Parameter Cuaca (%)",
            color_discrete_sequence=['#0284C7']
        )
        fig_imp_w.update_traces(
            texttemplate="%{x:.2f}%",
            textposition="outside",
            cliponaxis=False,
        )
        fig_imp_w.update_xaxes(range=[0, float(imp_w['Kontribusi (%)'].max()) * 1.25])
        tampil_chart(fig_imp_w)
    st.caption(
        "Kontribusi antarparameter cuaca relatif merata dan beberapa parameter saling berkorelasi tinggi, "
        "sehingga peringkatnya tidak boleh ditafsirkan sebagai hubungan sebab-akibat."
    )

    with st.expander("📋 Sampel Perbandingan Hasil Prediksi Data Uji (H+1)"):
        st.dataframe(df_pred_sample, hide_index=True, **LEBAR_PENUH)

    status_konv_mlp = (
        f"konvergen pada iterasi {results['MLP']['n_iter']} dari maksimum {results['MLP']['max_iter']}"
        if results['MLP']['converged']
        else f"belum konvergen hingga batas {results['MLP']['max_iter']} iterasi"
    )
    with st.expander("⚠️ Catatan Metodologi & Keterbatasan"):
        st.markdown(
            f"- **Cakupan musim:** Data mencakup satu stasiun dan periode **{PERIODE_BULAN}** "
            "(musim kemarau/kabut asap hingga awal peralihan hujan); model belum teruji penuh pada puncak musim hujan.\n"
            f"- **Konvergensi MLP:** Pada split acak 80:20, `MLPClassifier` {status_konv_mlp}.\n"
            "- **Pencegahan *data leakage*:** Sheet `Data_Ternormalisasi` pada file Excel hanya berfungsi sebagai lampiran visual rentang [0, 1]; "
            "dalam pemodelan di dashboard dan notebook, `MinMaxScaler` selalu di-*fit* secara eksklusif pada data latih (`X_train`).\n"
            "- **Sifat sirkular arah angin:** `wind_direction_10m_dominant (°)` dinormalisasi linear (`0°–360°`), "
            "sehingga sudut `1°` dan `359°` tampak berjauhan padahal sama-sama arah Utara. Transformasi trigonometri (`sin`/`cos`) disarankan pada pengembangan lanjutan.\n"
            "- **Ukuran sampel & hiperparameter:** Data uji relatif kecil (36 hari), hiperparameter ditetapkan tetap (tidak di-tuning), "
            "dan indeks PM2.5 dari aqicn.org belum tervalidasi resmi.\n"
            "- **Arsitektur prototipe:** Dashboard melatih model secara langsung dari file Excel sumber tunggal di dalam `@st.cache_resource` "
            "agar 100% konsisten dengan ketiga skema evaluasi dan tidak bergantung pada kecocokan versi file `.pkl`. Tidak terhubung ke data *real-time*."
        )

# ==============================================================
# TAB 3: SIMULASI PREDIKSI
# ==============================================================
with tab3:
    st.markdown("#### 🌤️ Pilih Skenario Cuaca Hari Ini")
    st.caption(
        f"Simulasi berdasarkan model yang dilatih dengan data historis **{PERIODE_BULAN}**. "
        "Hasilnya bukan prakiraan resmi; rujuk BMKG dan KLHK untuk informasi resmi."
    )
    skenario = st.radio(
        "Gunakan skenario cepat atau sesuaikan angka secara manual di bawah:",
        list(SKENARIO_PRESETS.keys()),
        horizontal=True
    )

    preset = SKENARIO_PRESETS[skenario]
    sk_id = preset["id"]
    daftar_arah = list(ARAH_ANGIN_MAP.keys())
    idx_arah_default = daftar_arah.index(preset["arah"])

    with st.form("form_prediksi_ramah_pengguna"):
        st.markdown("##### 1. Parameter Utama Hari Ini")
        c_u1, c_u2, c_u3 = st.columns(3)
        with c_u1:
            pm25_today = st.number_input(
                "Indeks PM2.5 (AQI) Hari Ini", 0.0, 600.0, preset["pm25"], step=5.0,
                key=f"pm25_{sk_id}"
            )
        with c_u2:
            precip = st.number_input(
                "Curah Hujan Hari Ini (mm)", 0.0, 100.0, preset["precip"], step=1.0,
                key=f"precip_{sk_id}"
            )
        with c_u3:
            t_max = st.number_input(
                "Suhu Tertinggi Siang Ini (°C)", 22.0, 40.0, preset["t_max"], step=0.5,
                key=f"tmax_{sk_id}"
            )

        with st.expander("⚙️ Pengaturan Cuaca Detail (Opsional — Sudah Terisi Otomatis Sesuai Skenario)"):
            d1, d2, d3 = st.columns(3)
            with d1:
                t_mean = st.number_input(
                    "Suhu Rata-rata (°C)", 20.0, 38.0, preset["t_mean"], step=0.1,
                    key=f"tmean_{sk_id}"
                )
                t_min = st.number_input(
                    "Suhu Minimum Malam/Pagi (°C)", 18.0, 32.0, preset["t_min"], step=0.1,
                    key=f"tmin_{sk_id}"
                )
                rh_mean = st.slider(
                    "Kelembapan Udara (%)", 40, 100, preset["rh"],
                    key=f"rh_{sk_id}"
                )
            with d2:
                arah_label = st.selectbox(
                    "Arah Angin Dominan", daftar_arah, index=idx_arah_default,
                    key=f"arah_{sk_id}"
                )
                w_dir = ARAH_ANGIN_MAP[arah_label]
                w_max = st.number_input(
                    "Kecepatan Angin Maksimum (km/jam)", 0.0, 40.0, preset["w_max"], step=0.5,
                    key=f"wmax_{sk_id}"
                )
            with d3:
                w_mean = st.number_input(
                    "Kecepatan Angin Rata-rata (km/jam)", 0.0, 30.0, preset["w_mean"], step=0.5,
                    key=f"wmean_{sk_id}"
                )
                sun_jam = st.slider(
                    "Lama Matahari Bersinar (Jam)", 0.0, 12.0, preset["sun_jam"], step=0.5,
                    key=f"sun_{sk_id}"
                )
                sun = sun_jam * 3600.0

        submitted = st.form_submit_button(
            "🔍 Prediksi Kategori Udara Besok (H+1)", type="primary", **LEBAR_PENUH
        )

    if submitted:
        # Validasi konsistensi fisik input cuaca
        errors = []
        if not (t_min <= t_mean <= t_max):
            errors.append(
                f"Urutan suhu tidak konsisten: Suhu Minimum ({t_min:.1f}°C) ≤ "
                f"Suhu Rata-rata ({t_mean:.1f}°C) ≤ Suhu Maksimum ({t_max:.1f}°C) harus terpenuhi."
            )
        if w_mean > w_max:
            errors.append(
                f"Kecepatan angin tidak konsisten: Kecepatan Rata-rata ({w_mean:.1f} km/jam) "
                f"tidak boleh melebihi Kecepatan Maksimum ({w_max:.1f} km/jam)."
            )

        if errors:
            for err in errors:
                st.error(f"❌ {err}")
        else:
            input_df = pd.DataFrame(
                [[t_mean, t_max, t_min, w_max, w_dir, sun, precip, rh_mean, w_mean, pm25_today]],
                columns=FEATURE_COLS
            )
            input_scaled = scaler.transform(input_df)

            pred_xgb = CLASS_NAMES[int(results["XGBoost"]["model"].predict(input_scaled)[0])]
            prob_xgb = np.max(results["XGBoost"]["model"].predict_proba(input_scaled)) * 100

            pred_mlp = CLASS_NAMES[int(results["MLP"]["model"].predict(input_scaled)[0])]
            prob_mlp = np.max(results["MLP"]["model"].predict_proba(input_scaled)) * 100

            pred_base = CLASS_NAMES[kategori_dari_indeks(pm25_today)]

            st.markdown("#### 📌 Hasil Prediksi Kategori Udara Besok (H+1)")
            res_c1, res_c2, res_c3 = st.columns(3)

            for col, title, pred, prob in [
                (res_c1, "Model Utama (XGBoost)", pred_xgb, prob_xgb),
                (res_c2, "Model Pembanding (MLP)", pred_mlp, prob_mlp),
                (res_c3, "Baseline (Persistence)", pred_base, None),
            ]:
                st_cfg = STATUS_STYLE[pred]
                keterangan = (
                    f"Tingkat Keyakinan: {prob:.1f}%" if prob is not None
                    else "Kategori besok = kategori hari ini"
                )
                with col:
                    st.markdown(f"""
                    <div class="pred-card" style="background:{st_cfg['bg']}; border-left: 6px solid {st_cfg['border']};">
                        <div class="pred-title">{title}</div>
                        <div class="pred-class">{st_cfg['icon']} {pred}</div>
                        <div class="pred-conf">{keterangan}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    if prob is not None:
                        st.progress(int(min(prob, 100)))

            st.markdown("#### 🛡️ Rekomendasi Mitigasi Kesehatan")
            if pred_xgb == "Baik":
                st.success("✅ **Kualitas udara besok diprediksi Baik (XGBoost).** Aman untuk seluruh aktivitas luar ruangan dan olahraga.")
            elif pred_xgb == "Sedang":
                st.warning("⚠️ **Kualitas udara besok diprediksi Sedang (XGBoost).** Kelompok sensitif (penderita asma/ISPA) sebaiknya membatasi aktivitas fisik berat di luar ruangan.")
            elif pred_xgb == "Tidak Sehat":
                st.warning("😷 **Udara besok berpotensi Tidak Sehat (XGBoost).** Gunakan masker KN95/KF94 saat beraktivitas di luar dan kurangi paparan bagi anak-anak serta lansia.")
            else:
                st.error("🚨 **Peringatan Dini Bahaya Kabut Asap (XGBoost):** Udara besok diprediksi **Sangat Tidak Sehat / Berbahaya**. Tutup rapat ventilasi/jendela, hindari aktivitas luar ruangan, dan siapkan perlindungan pernapasan.")

            # Peringatan kehati-hatian bila MLP atau Baseline memprediksi kategori lebih buruk
            rank_xgb = SEVERITY_RANK[pred_xgb]
            lebih_buruk = []
            if SEVERITY_RANK[pred_mlp] > rank_xgb:
                lebih_buruk.append(f"**MLP** memprediksi **{pred_mlp}** ({prob_mlp:.1f}%)")
            if SEVERITY_RANK[pred_base] > rank_xgb:
                lebih_buruk.append(f"**Baseline Persistence** memprediksi **{pred_base}**")

            if lebih_buruk:
                st.warning(
                    "🔎 **Catatan Kewaspadaan Antar-Model:** Meskipun model utama (XGBoost) memprediksi "
                    f"**{pred_xgb}**, pembanding lain menunjukkan potensi lebih buruk ("
                    + " dan ".join(lebih_buruk)
                    + "). Terapkan prinsip kehati-hatian dan pantau pembaruan resmi BMKG/KLHK."
                )
            elif len({pred_xgb, pred_mlp, pred_base}) > 1:
                st.info(
                    f"ℹ️ **Perbedaan Antar-Model:** XGBoost memprediksi **{pred_xgb}**, "
                    f"MLP memprediksi **{pred_mlp}**, dan Baseline memprediksi **{pred_base}**. "
                    "Selalu konfirmasi dengan data pemantauan udara aktual sebelum beraktivitas."
                )