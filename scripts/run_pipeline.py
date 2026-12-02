import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.loader import load_raw_files, merge_datasets
from src.features.engineering import (
    CROP_OPT,
    add_interaction_features,
    add_polynomial_features,
    add_aggregated_stats,
    add_grow_score,
    add_stress_indicators,
    add_time_features,
)
from src.mining.miner import build_transactions, run_apriori, run_kmeans
from src.models.trainer import train_all_models

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
REPORTS_DIR = OUTPUTS_DIR / "reports"

STEP_NAMES = {
    "01": "Chuẩn bị & ghép dữ liệu",
    "02": "Phân tích khám phá dữ liệu",
    "03": "Tiền xử lý dữ liệu",
    "04": "Kỹ thuật đặc trưng",
    "05": "Khai phá dữ liệu",
    "06": "Huấn luyện & đánh giá mô hình",
}


def preprocess(df):
    numeric_cols = [
        "hg/ha_yield",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ]
    df = df[df["Year"].between(1990, 2013)].copy()
    df = df[(df["hg/ha_yield"] > 0)].copy()
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=numeric_cols).reset_index(drop=True)

    for col in ["average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp", "hg/ha_yield"]:
        low, high = df[col].quantile([0.01, 0.99])
        df[col] = df[col].clip(low, high)

    df["log_yield"] = np.log1p(df["hg/ha_yield"])
    df["yield_cat"] = pd.qcut(df["hg/ha_yield"], q=3, labels=["Low", "Medium", "High"])
    df["rain_cat"] = pd.qcut(df["average_rain_fall_mm_per_year"], q=3, labels=["Low", "Medium", "High"])
    df["temp_cat"] = pd.qcut(df["avg_temp"], q=3, labels=["Cold", "Temperate", "Hot"])
    df["pest_cat"] = pd.qcut(df["pesticides_tonnes"], q=3, labels=["LowPest", "ModeratePest", "HighPest"])

    df["Area_enc"] = LabelEncoder().fit_transform(df["Area"].astype(str))
    df["Item_enc"] = LabelEncoder().fit_transform(df["Item"].astype(str))
    return df


def run_step(step_id):
    for directory in (PROC_DIR, FIGURES_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    if step_id == "01":
        raw = load_raw_files(RAW_DIR)
        df = merge_datasets(raw)
        PROC_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROC_DIR / "crop_yield_raw.csv", index=False)
        print(f"[pipeline] Đã lưu {len(df):,} dòng dữ liệu hợp nhất")
        return

    if step_id in {"02", "03", "04", "05", "06"}:
        raw_path = PROC_DIR / "crop_yield_raw.csv"
        if not raw_path.exists():
            raise FileNotFoundError("Chưa có dữ liệu hợp nhất. Hãy chạy bước 01 trước.")
        df = pd.read_csv(raw_path)

    if step_id == "02":
        print("[pipeline] Phân tích EDA được hiển thị trực tiếp trong trang Streamlit.")
        return

    if step_id == "03":
        df = preprocess(df)
        df.to_csv(PROC_DIR / "crop_yield_processed.csv", index=False)
        print(f"[pipeline] Đã lưu {len(df):,} dòng sau tiền xử lý")
        return

    if step_id == "04":
        df = preprocess(df)
        df = add_interaction_features(df)
        df = add_polynomial_features(df)
        df = add_aggregated_stats(df)
        df = add_grow_score(df)
        df = add_stress_indicators(df)
        df = add_time_features(df)

        df["log_pesticides"] = np.log1p(df["pesticides_tonnes"])
        df["log_rain"] = np.log1p(df["average_rain_fall_mm_per_year"])
        exclude = {
            "Area", "Item", "hg/ha_yield", "log_yield",
            "yield_cat", "rain_cat", "temp_cat", "pest_cat",
            "Area_enc", "Item_enc",
        }
        feature_names = [c for c in df.columns if c not in exclude and df[c].dtype != object]
        X = df[feature_names].copy()
        for col in feature_names:
            X[col] = X[col].fillna(X[col].median())

        mean = X.mean()
        scale = X.std(ddof=0).replace(0, 1)
        X_scaled = (X - mean) / scale
        df_scaled = X_scaled.copy()
        df_scaled["log_yield"] = df["log_yield"]
        df_scaled["hg/ha_yield"] = df["hg/ha_yield"]
        df_scaled["Area"] = df["Area"]
        df_scaled["Item"] = df["Item"]
        df_scaled["Year"] = df["Year"]
        df_scaled["yield_vs_crop_mean"] = df["yield_vs_crop_mean"]
        df_scaled.to_csv(PROC_DIR / "crop_yield_features.csv", index=False)

        scaler_params = {
            "feature_names": feature_names,
            "mean": mean.to_dict(),
            "scale": scale.to_dict(),
            "crop_opt": CROP_OPT,
            "bounds": {},
        }
        with open(PROC_DIR / "scaler_params.json", "w", encoding="utf-8") as f:
            json.dump(scaler_params, f, ensure_ascii=False, indent=2)
        print(f"[pipeline] Đã tạo {len(feature_names)} đặc trưng")
        return

    if step_id == "05":
        df = preprocess(df)
        transactions = build_transactions(df)
        mining = run_apriori(transactions)
        cluster = run_kmeans(df)

        rules = mining["rules"].copy()
        top_rules = []
        for _, rule in rules.head(50).iterrows():
            top_rules.append({
                "antecedents": sorted(list(rule["antecedents"])),
                "consequents": sorted(list(rule["consequents"])),
                "support": float(rule["support"]),
                "confidence": float(rule["confidence"]),
                "lift": float(rule["lift"]),
            })
        apriori_report = {
            "total": len(rules),
            "rules_high_yield": len(mining["rules_high"]),
            "rules_low_yield": len(mining["rules_low"]),
            "top50": top_rules,
        }
        with open(REPORTS_DIR / "apriori_rules.json", "w", encoding="utf-8") as f:
            json.dump(apriori_report, f, ensure_ascii=False, indent=2)

        cluster_summary = {
            "k": cluster["k"],
            "silhouette": cluster["silhouette"],
            "clusters": cluster["profiles"],
        }
        with open(REPORTS_DIR / "cluster_summary.json", "w", encoding="utf-8") as f:
            json.dump(cluster_summary, f, ensure_ascii=False, indent=2)
        print("[pipeline] Đã lưu kết quả Apriori và K-Means")
        return

    if step_id == "06":
        features_path = PROC_DIR / "crop_yield_features.csv"
        scaler_path = PROC_DIR / "scaler_params.json"
        if not features_path.exists() or not scaler_path.exists():
            raise FileNotFoundError("Chưa có đặc trưng. Hãy chạy bước 04 trước.")

        df = pd.read_csv(features_path)
        with open(scaler_path, "r", encoding="utf-8") as f:
            sp = json.load(f)
        feature_names = sp["feature_names"]
        train_mask = df["Year"] <= 2008
        test_mask = df["Year"] > 2008
        X_train = df.loc[train_mask, feature_names].fillna(0).values
        X_test = df.loc[test_mask, feature_names].fillna(0).values
        y_train = df.loc[train_mask, "log_yield"].values
        y_test = df.loc[test_mask, "log_yield"].values
        y_raw_test = df.loc[test_mask, "hg/ha_yield"].values

        comparison, results = train_all_models(
            X_train, y_train, X_test, y_test, y_raw_test, xgb_n_iter=20
        )
        comparison.to_json(REPORTS_DIR / "model_comparison.json", orient="records", force_ascii=False)

        xgb_result = next((r for r in results if r["model"] == "XGBoost (Tuned)"), None)
        if xgb_result is None:
            raise RuntimeError("Không tìm thấy kết quả mô hình XGBoost (Tuned)")
        best = xgb_result
        final_report = {
            "metrics": {
                "R2": float(best["R2"]),
                "MAE": float(best["MAE"]),
                "RMSE": float(best["RMSE"]),
                "MAPE": float(best["MAPE"]),
            },
            "best_model": best["model"],
            "cv_scores": best.get("cv_scores", []),
        }
        with open(REPORTS_DIR / "final_report.json", "w", encoding="utf-8") as f:
            json.dump(final_report, f, ensure_ascii=False, indent=2)

        feature_importance = {}
        xgb_result = next((r for r in results if r["model"] == "XGBoost (Tuned)"), None)
        if xgb_result and hasattr(xgb_result["fitted_model"], "feature_importances_"):
            feature_importance = {
                name: float(value)
                for name, value in zip(feature_names, xgb_result["fitted_model"].feature_importances_)
            }
        feature_importance_path = REPORTS_DIR / "feature_importance.json"
        temporary_path = feature_importance_path.with_suffix(".json.tmp")
        with open(temporary_path, "w", encoding="utf-8") as f:
            json.dump(feature_importance, f, ensure_ascii=False, indent=2)
        temporary_path.replace(feature_importance_path)
        print("[pipeline] Đã huấn luyện và lưu mô hình")


def main():
    parser = argparse.ArgumentParser(description="Crop Yield Python Pipeline")
    parser.add_argument("--step", default="all", help="Bước: 01, 02, 03, 04, 05, 06 hoặc all")
    args = parser.parse_args()

    print("=" * 60)
    print("  DỰ BÁO NĂNG SUẤT CÂY TRỒNG")
    print("  CO3029 | Nguyễn Trí Thành — 2313127 — L01")
    print("=" * 60)

    if args.step == "all":
        steps = list(STEP_NAMES)
    elif args.step in STEP_NAMES:
        steps = [args.step]
    else:
        parser.error("Giá trị --step không hợp lệ")

    required = [
        "yield_df.csv", "yield.csv", "pesticides.csv",
        "rainfall.csv", "temperature.csv",
    ]
    missing = [name for name in required if not (RAW_DIR / name).exists()]
    if missing:
        print("Thiếu file dữ liệu:")
        for name in missing:
            print(f"  - {name}")
        sys.exit(1)

    started = time.time()
    for step_id in steps:
        print(f"\n[{step_id}] {STEP_NAMES[step_id]}")
        run_step(step_id)

    print("\n" + "=" * 60)
    print(f"  HOÀN TẤT trong {time.time() - started:.1f}s")
    print("  Pipeline Python đã tạo dữ liệu, mô hình và báo cáo.")
    print("=" * 60)


if __name__ == "__main__":
    main()
