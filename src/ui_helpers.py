import json
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import streamlit as st

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PROC_DIR = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# -------------------------------------------------------------
# CACHED DATA LOADERS
# -------------------------------------------------------------
@st.cache_data
def load_meta():
    path = DATA_PROC_DIR / "meta.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_scaler_params():
    path = DATA_PROC_DIR / "scaler_params.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_final_report():
    path = REPORTS_DIR / "final_report.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_model_comparison():
    path = REPORTS_DIR / "model_comparison.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data
def load_apriori_rules():
    path = REPORTS_DIR / "apriori_rules.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_cluster_summary():
    path = REPORTS_DIR / "cluster_summary.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_feature_importance():
    path = REPORTS_DIR / "feature_importance.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data
def load_processed_df():
    path = DATA_PROC_DIR / "crop_yield_processed.csv"
    if path.exists():
        df = pd.read_csv(path)
        return df
    return pd.DataFrame()

@st.cache_resource
def load_best_model():
    path = MODELS_DIR / "xgb_best_model.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None

# -------------------------------------------------------------
# PREDICTION HELPER
# -------------------------------------------------------------
@st.cache_data
def get_precomputed_stats():
    df = load_processed_df()
    sp = load_scaler_params()
    if df.empty:
        return {}, {}, {}, {}, []

    crop_stats = df.groupby("Item").agg(
        aver_crop_mean=("average_rain_fall_mm_per_year", "mean"),
        aver_crop_std=("average_rain_fall_mm_per_year", "std"),
        avg__crop_mean=("avg_temp", "mean"),
        avg__crop_std=("avg_temp", "std"),
        pest_crop_mean=("pesticides_tonnes", "mean"),
        pest_crop_std=("pesticides_tonnes", "std"),
        yield_mean=("hg/ha_yield", "mean"),
        yield_std=("hg/ha_yield", "std")
    ).to_dict("index")

    area_stats = df.groupby("Area").agg(
        aver_area_mean=("average_rain_fall_mm_per_year", "mean"),
        aver_area_std=("average_rain_fall_mm_per_year", "std"),
        avg__area_mean=("avg_temp", "mean"),
        avg__area_std=("avg_temp", "std"),
        yield_mean=("hg/ha_yield", "mean")
    ).to_dict("index")

    areas = sorted(df["Area"].unique().tolist())
    items = sorted(df["Item"].unique().tolist())
    area2enc = {a: i for i, a in enumerate(areas)}
    item2enc = {item: i for i, item in enumerate(items)}

    return crop_stats, area_stats, area2enc, item2enc, items

def predict_single(area: str, item: str, year: int, rain: float, pest: float, temp: float, yield_dev: float = 0.0):
    """
    Tạo vector 44 đặc trưng theo đúng chuẩn của pipeline Python và chạy dự báo bằng XGBoost.
    """
    model = load_best_model()
    sp = load_scaler_params()
    crop_stats, area_stats, area2enc, item2enc, _ = get_precomputed_stats()

    if model is None or not sp:
        return None

    c_stat = crop_stats.get(item, {})
    a_stat = area_stats.get(area, {})
    opt = sp.get("crop_opt", {}).get(item, {"rain": 800, "temp": 22})

    log_pest = np.log1p(pest)
    log_r = np.log1p(rain)
    year_norm = (year - 1990) / (2013 - 1990)
    decade = (year // 10) * 10
    rain_x_t = rain * temp
    pest_x_r = log_pest * log_r
    pest_x_t = log_pest * temp
    rain_per_t = rain / (abs(temp) + 1)
    temp_rain_r = temp / (log_r + 1)
    rain_sq = rain ** 2
    temp_sq = temp ** 2
    pest_sq = log_pest ** 2
    rain_sqrt = np.sqrt(rain)
    temp_abs = abs(temp - 20.5426)

    d_r = abs(rain - opt["rain"])
    d_t = abs(temp - opt["temp"])
    grow_score = np.exp(-d_r / 500) * np.exp(-d_t / 8)

    heat_stress = int(temp > 32)
    drought_stress = int(rain < 250)
    flood_risk = int(rain > 2500)
    frost_risk = int(temp < 5)
    stress_count = heat_stress + drought_stress + flood_risk + frost_risk

    is_high_yield = int(item in ["Potatoes", "Cassava", "Sweet potatoes", "Yams", "Plantains and others"])

    feat_dict = {
        "Year": year,
        "average_rain_fall_mm_per_year": rain,
        "pesticides_tonnes": pest,
        "avg_temp": temp,
        "Area_enc": area2enc.get(area, 0),
        "Item_enc": item2enc.get(item, 0),
        "log_pesticides": log_pest,
        "log_rain": log_r,
        "year_norm": year_norm,
        "decade": decade,
        "rain_x_temp": rain_x_t,
        "pest_x_rain": pest_x_r,
        "pest_x_temp": pest_x_t,
        "rain_per_temp": rain_per_t,
        "temp_rain_ratio": temp_rain_r,
        "rain_sq": rain_sq,
        "temp_sq": temp_sq,
        "pest_sq": pest_sq,
        "rain_sqrt": rain_sqrt,
        "temp_abs": temp_abs,
        "aver_crop_mean": c_stat.get("aver_crop_mean", 1149.0),
        "aver_crop_std": c_stat.get("aver_crop_std", 684.0),
        "avg__crop_mean": c_stat.get("avg__crop_mean", 20.5),
        "avg__crop_std": c_stat.get("avg__crop_std", 5.9),
        "pest_crop_mean": c_stat.get("pest_crop_mean", 36991.0),
        "pest_crop_std": c_stat.get("pest_crop_std", 58051.0),
        "aver_area_mean": a_stat.get("aver_area_mean", 1149.0),
        "aver_area_std": a_stat.get("aver_area_std", 0.0),
        "avg__area_mean": a_stat.get("avg__area_mean", 20.5),
        "avg__area_std": a_stat.get("avg__area_std", 1.4),
        "yield_vs_crop_mean": yield_dev,
        "grow_score": grow_score,
        "rain_dev_from_opt": d_r,
        "temp_dev_from_opt": d_t,
        "heat_stress": heat_stress,
        "drought_stress": drought_stress,
        "flood_risk": flood_risk,
        "frost_risk": frost_risk,
        "stress_count": stress_count,
        "years_since_base": year - 1990,
        "year_norm": (year - 1990) / (2013 - 1990),
        "decade": decade,
        "is_modern": int(year >= 2005),
        "decade_2000s": int(decade == 2000),
        "decade_2010s": int(decade == 2010),
        "is_high_yield_crop": is_high_yield
    }

    vec = []
    unscaled_cols = {"Year", "Area_enc", "Item_enc"}
    for i, name in enumerate(sp["feature_names"]):
        val = feat_dict[name]
        if name not in unscaled_cols:
            mean_val = sp["mean"].get(name, 0.0) if isinstance(sp["mean"], dict) else sp["mean"][i]
            scale_val = sp["scale"].get(name, 1.0) if isinstance(sp["scale"], dict) else sp["scale"][i]
            scale_val = scale_val if scale_val != 0 else 1.0
            val = (val - mean_val) / scale_val
        vec.append(val)

    X_input = np.array(vec).reshape(1, -1)
    y_pred_log = model.predict(X_input)[0]
    y_pred_raw = float(np.expm1(y_pred_log))

    # Đơn vị quy đổi
    # 1 hg = 100g = 0.1 kg. 1 hg/ha = 0.1 kg/ha = 0.001 tạ/ha = 0.0001 tấn/ha
    yield_kg_ha = y_pred_raw * 0.1
    yield_ta_ha = y_pred_raw * 0.001
    yield_tan_ha = y_pred_raw * 0.0001

    crop_mean_yield = c_stat.get("yield_mean", y_pred_raw)
    diff_pct = ((y_pred_raw - crop_mean_yield) / (crop_mean_yield + 1)) * 100

    return {
        "yield_hg_ha": y_pred_raw,
        "yield_kg_ha": yield_kg_ha,
        "yield_ta_ha": yield_ta_ha,
        "yield_tan_ha": yield_tan_ha,
        "crop_mean_yield": crop_mean_yield,
        "diff_pct": diff_pct,
        "grow_score": grow_score,
        "opt_rain": opt["rain"],
        "opt_temp": opt["temp"],
        "d_rain": d_r,
        "d_temp": d_t,
        "stresses": {
            "heat_stress": heat_stress,
            "drought_stress": drought_stress,
            "flood_risk": flood_risk,
            "frost_risk": frost_risk,
            "stress_count": stress_count
        },
        "raw_features": feat_dict
    }

# -------------------------------------------------------------
# UI STYLING & SIDEBAR
# -------------------------------------------------------------
def apply_custom_css():
    st.markdown("""
        <style>
        /* Card styling */
        .metric-card {
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 3px 6px rgba(0,0,0,0.06);
            border-left: 5px solid #2e7d32;
            margin-bottom: 12px;
        }
        .metric-card h4 {
            margin: 0;
            font-size: 0.95rem;
            color: #555;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .metric-card .val {
            font-size: 1.8rem;
            font-weight: 700;
            color: #1b5e20;
            margin: 6px 0;
        }
        .metric-card .sub {
            font-size: 0.82rem;
            color: #666;
        }

        /* Banner Header */
        .header-banner {
            background: linear-gradient(120deg, #1b5e20 0%, #2e7d32 50%, #43a047 100%);
            color: white;
            padding: 24px 28px;
            border-radius: 14px;
            margin-bottom: 25px;
            box-shadow: 0 4px 12px rgba(27,94,32,0.2);
        }
        .header-banner h1 {
            color: white !important;
            margin: 0;
            font-size: 2.1rem;
            font-weight: 800;
        }
        .header-banner p {
            color: #e8f5e9;
            margin: 8px 0 0 0;
            font-size: 1.05rem;
        }

        /* Badge Pills */
        .badge-pill {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 6px;
        }
        .badge-green { background: #e8f5e9; color: #2e7d32; border: 1px solid #a5d6a7; }
        .badge-blue { background: #e3f2fd; color: #1565c0; border: 1px solid #90caf9; }
        .badge-orange { background: #fff3e0; color: #e65100; border: 1px solid #ffcc80; }
        .badge-red { background: #ffebee; color: #c62828; border: 1px solid #ef9a9a; }
        </style>
    """, unsafe_allow_html=True)

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 10px 0;">
            <h2 style="color: #2e7d32; margin-bottom: 0;">🌾 CROP YIELD</h2>
            <p style="color: #666; font-size: 0.88rem; margin-top: 2px;">Dự Báo Năng Suất Cây Trồng</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        st.markdown("### 📌 Thông Tin Đề Tài")
        st.markdown("""
        - **Học phần:** Khai phá dữ liệu CO3029
        - **Đề tài:** Dự báo Năng suất cây trồng
        - **Giảng viên:** TS. Bùi Tiến Đức
        - **Sinh viên:** Nguyễn Trí Thành
        - **MSSV:** 2313127
        - **Lớp:** L02
        - **Tập dữ liệu:** Kaggle Crop Yield (1990–2013)
        - **Quy mô:** 28,242 dòng × 101 quốc gia
        """)

        st.markdown("---")
        st.markdown("### ⚙️ Trạng Thái Hệ Thống")
        model = load_best_model()
        if model is not None:
            st.success("✅ XGBoost Tuned: Sẵn sàng")
        else:
            st.error("❌ Model: Chưa nạp")

        rep = load_final_report()
        if rep:
            metrics = rep.get("metrics", {}) if isinstance(rep.get("metrics"), dict) else rep.get("best_model", {})
            r2 = metrics.get("R2", 0.9991)
            mae = metrics.get("MAE", 1673)
            st.markdown(f"""
            - **R² Test:** `{r2:.4f}`
            - **MAE Test:** `{mae:,.0f} hg/ha`
            """)

        st.markdown("---")
        st.caption("© 2026 Nguyễn Trí Thành - CO3029")
