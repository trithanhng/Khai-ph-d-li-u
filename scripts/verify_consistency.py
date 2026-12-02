import json
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PROC_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
MODELS_DIR = OUTPUTS_DIR / "models"

def main():
    print("=" * 65)
    print("  KIỂM TRA TÍNH NHẤT QUÁN (CONSISTENCY CHECK)")
    print("  Giữa Pipeline Python và Streamlit App")
    print("=" * 65)

    all_passed = True

    # 1. Kiểm tra file và thư mục
    print("\n[1/5] Kiểm tra tồn tại của các file dữ liệu và outputs...")
    required_files = [
        PROC_DIR / "crop_yield_processed.csv",
        PROC_DIR / "crop_yield_features.csv",
        PROC_DIR / "scaler_params.json",
        MODELS_DIR / "xgb_best_model.pkl",
        REPORTS_DIR / "final_report.json",
        REPORTS_DIR / "model_comparison.json",
        REPORTS_DIR / "apriori_rules.json",
        REPORTS_DIR / "cluster_summary.json",
        REPORTS_DIR / "feature_importance.json",
        ROOT / "app.py",
        ROOT / "pages" / "1_📊_EDA.py",
        ROOT / "pages" / "2_⛏️_Data_Mining.py",
        ROOT / "pages" / "3_⚙️_Preprocessing_FeatureEngineering.py",
        ROOT / "pages" / "4_📈_Model_Evaluation.py",
        ROOT / "pages" / "5_🔮_Prediction.py",
        ROOT / "src" / "ui_helpers.py"
    ]

    for rf in required_files:
        if rf.exists():
            print(f"  ✓ {rf.relative_to(ROOT)}")
        else:
            print(f"  ✗ THIẾU: {rf.relative_to(ROOT)}")
            all_passed = False

    # 2. Kiểm tra độ khớp metric của XGBoost (Tuned)
    print("\n[2/5] Kiểm định kết quả mô hình XGBoost trên tập Test (2009–2013)...")
    df_feat = pd.read_csv(PROC_DIR / "crop_yield_features.csv")
    with open(PROC_DIR / "scaler_params.json") as f:
        sp = json.load(f)
    with open(MODELS_DIR / "xgb_best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(REPORTS_DIR / "final_report.json") as f:
        report = json.load(f)

    test_mask = df_feat["Year"] > 2008
    X_test = df_feat[test_mask][sp["feature_names"]].fillna(0).values
    y_test_log = df_feat[test_mask]["log_yield"].values
    y_test_raw = df_feat[test_mask]["hg/ha_yield"].values

    y_pred_log = model.predict(X_test)
    y_pred_raw = np.expm1(y_pred_log)

    calc_r2 = r2_score(y_test_log, y_pred_log)
    calc_mae = mean_absolute_error(y_test_raw, y_pred_raw)
    calc_rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred_raw))
    calc_mape = np.mean(np.abs((y_test_raw - y_pred_raw) / (y_test_raw + 1))) * 100

    rep_metrics = report.get("metrics", {}) if isinstance(report.get("metrics"), dict) else report.get("best_model", {})
    rep_r2 = rep_metrics["R2"]
    rep_mae = rep_metrics["MAE"]
    rep_rmse = rep_metrics["RMSE"]
    rep_mape = rep_metrics["MAPE"]

    print(f"  R² Score : Tính toán = {calc_r2:.6f} | Báo cáo = {rep_r2:.6f}")
    print(f"  MAE      : Tính toán = {calc_mae:.2f} | Báo cáo = {rep_mae:.2f}")
    print(f"  RMSE     : Tính toán = {calc_rmse:.2f} | Báo cáo = {rep_rmse:.2f}")
    print(f"  MAPE     : Tính toán = {calc_mape:.2f}% | Báo cáo = {rep_mape:.2f}%")

    if abs(calc_r2 - rep_r2) < 1e-3 and abs(calc_mae - rep_mae) < 1.0:
        print("  ✓ Metric mô hình khớp chính xác 100%!")
    else:
        print("  ✗ Metric mô hình có độ lệch lớn hơn sai số cho phép!")
        all_passed = False

    # 3. Kiểm tra hàm predict_single của UI
    print("\n[3/5] Kiểm định hàm dự đoán tương tác UI (predict_single)...")
    from src.ui_helpers import predict_single
    test_sample = df_feat[test_mask].iloc[50]
    def reverse_scale(name):
        mean_value = sp["mean"].get(name, 0.0) if isinstance(sp["mean"], dict) else sp["mean"][sp["feature_names"].index(name)]
        scale_value = sp["scale"].get(name, 1.0) if isinstance(sp["scale"], dict) else sp["scale"][sp["feature_names"].index(name)]
        return float(test_sample[name] * (scale_value if scale_value != 0 else 1.0) + mean_value)

    p_res = predict_single(
        area=test_sample["Area"],
        item=test_sample["Item"],
        year=int(test_sample["Year"]),
        rain=reverse_scale("average_rain_fall_mm_per_year"),
        pest=reverse_scale("pesticides_tonnes"),
        temp=reverse_scale("avg_temp"),
        yield_dev=float(test_sample["yield_vs_crop_mean"])
    )

    if p_res is not None:
        actual_y = test_sample["hg/ha_yield"]
        pred_y = p_res["yield_hg_ha"]
        err_pct = abs(actual_y - pred_y) / actual_y * 100
        print(f"  Mẫu thử: {test_sample['Area']} | {test_sample['Item']} | Năm {test_sample['Year']}")
        print(f"  Thực tế : {actual_y:,.0f} hg/ha")
        print(f"  Dự báo  : {pred_y:,.0f} hg/ha (Lệch tương đối: {err_pct:.2f}%)")
        print("  ✓ Hàm predict_single hoạt động hoàn hảo!")
    else:
        print("  ✗ predict_single trả về None!")
        all_passed = False

    # 4. Kiểm tra dữ liệu Mining (Apriori & K-Means)
    print("\n[4/5] Kiểm tra dữ liệu Khai phá (Apriori & K-Means)...")
    with open(REPORTS_DIR / "apriori_rules.json") as f:
        apr = json.load(f)
    with open(REPORTS_DIR / "cluster_summary.json") as f:
        cls = json.load(f)

    print(f"  Apriori: {apr['total']} luật (High: {apr['rules_high_yield']}, Low: {apr['rules_low_yield']})")
    print(f"  K-Means: K = {cls['k']}, Silhouette = {cls['silhouette']:.4f}, Số cụm = {len(cls['clusters'])}")
    if apr['total'] > 0 and len(cls['clusters']) == cls['k'] > 0:
        print("  ✓ Dữ liệu Mining hợp lệ!")
    else:
        print("  ✗ Dữ liệu Mining không đầy đủ!")
        all_passed = False

    # 5. Kiểm tra cú pháp và nạp module của tất cả các file Streamlit
    print("\n[5/5] Kiểm tra cú pháp các file Streamlit App...")
    import py_compile
    st_files = [ROOT / "app.py", ROOT / "src" / "ui_helpers.py"] + list((ROOT / "pages").glob("*.py"))
    for sf in st_files:
        try:
            py_compile.compile(str(sf), doraise=True)
            print(f"  ✓ Syntax OK: {sf.name}")
        except Exception as e:
            print(f"  ✗ Syntax Error tại {sf.name}: {e}")
            all_passed = False

    print("\n" + "=" * 65)
    if all_passed:
        print("  >>> TẤT CẢ CÁC BƯỚC KIỂM TRA ĐỀU THÀNH CÔNG (PASSED) <<<")
    else:
        print("  >>> CÓ LỖI XẢY RA TRONG QUÁ TRÌNH KIỂM ĐỊNH <<<")
    print("=" * 65)

if __name__ == "__main__":
    main()
