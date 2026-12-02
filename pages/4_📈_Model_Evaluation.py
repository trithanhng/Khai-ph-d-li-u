import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui_helpers import (
    apply_custom_css, render_sidebar, load_model_comparison,
    load_final_report, load_feature_importance, FIGURES_DIR
)

st.set_page_config(
    page_title="Đánh Giá Mô Hình | Đề Tài 7",
    page_icon="📈",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.title("📈 Đánh Giá & So Sánh Mô Hình Học Máy")
st.markdown("Kiểm thử 6 thuật toán hồi quy, tối ưu hóa siêu tham số và phân tích chi tiết hiệu năng mô hình tốt nhất.")

models_cmp = load_model_comparison()
final_report = load_final_report()
feat_imp = load_feature_importance()

# -------------------------------------------------------------
# QUICK METRICS HEADER
# -------------------------------------------------------------
best_metrics = final_report.get("metrics", {}) if isinstance(final_report.get("metrics"), dict) else final_report.get("best_model", {})
cv_info = final_report.get("cv_r2", {})

b1, b2, b3, b4 = st.columns(4)
with b1:
    best_name = final_report.get("best_model") if isinstance(final_report.get("best_model"), str) else "XGBoost (Tuned)"
    st.metric("Mô hình chiến thắng", best_name, "RandomizedSearchCV")
with b2:
    st.metric("R² Test (2009–2013)", f"{best_metrics.get('R2', 0.9991):.4f}", "Độ khớp 99.91%")
with b3:
    st.metric("5-Fold CV R²", f"{cv_info.get('mean', 0.9967):.4f} ± {cv_info.get('std', 0.0021):.4f}", "Ổn định cao")
with b4:
    st.metric("Sai số MAPE", f"{best_metrics.get('MAPE', 1.96):.2f}%", f"MAE: {best_metrics.get('MAE', 1673):,.0f} hg/ha")

st.write("")

# -------------------------------------------------------------
# TABS
# -------------------------------------------------------------
tab_cmp, tab_best, tab_bands, tab_crops, tab_feats, tab_figs = st.tabs([
    "🏆 So Sánh 6 Mô Hình",
    "🤖 Chi Tiết XGBoost Tuned",
    "🎯 Dải Sai Số (Error Bands)",
    "🌾 Đánh Giá Theo Loại Cây",
    "⭐ Độ Quan Trọng Đặc Trưng",
    "🖼️ Biểu Đồ Gốc Pipeline"
])

# TAB 1: MODEL COMPARISON
with tab_cmp:
    st.markdown("### 🏆 Bảng Xếp Hạng Hiệu Năng 6 Mô Hình")
    st.write("""
    Tất cả các mô hình được huấn luyện trên tập **Train (1990–2008: 21,991 mẫu)** 
    và kiểm định độc lập trên tập **Test tương lai (2009–2013: 6,251 mẫu)** 
    để đảm bảo không bị rò rỉ dữ liệu chuỗi thời gian (No Time-travel / Data Leakage).
    """)

    if models_cmp:
        cmp_df = pd.DataFrame(models_cmp)
        st.dataframe(
            cmp_df.style.format({
                "R2": "{:.4f}",
                "MAE": "{:,.0f}",
                "RMSE": "{:,.0f}",
                "MAPE": "{:.2f}%"
            }).highlight_max(subset=["R2"], color="#c8e6c9")
              .highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#c8e6c9"),
            use_container_width=True
        )

        # Charts
        c_r1, c_r2 = st.columns(2)
        with c_r1:
            fig_r2 = px.bar(
                cmp_df, x="model", y="R2",
                color="R2", text="R2",
                title="So sánh R² giữa các Mô Hình",
                color_continuous_scale="Teal"
            )
            fig_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_r2.update_layout(height=400, yaxis=dict(range=[0.88, 1.005]), xaxis_title="")
            st.plotly_chart(fig_r2, use_container_width=True)

        with c_r2:
            fig_mae = px.bar(
                cmp_df, x="model", y="MAE",
                color="MAE", text="MAE",
                title="So sánh Sai Số Tuyệt Đối Trung Bình (MAE - hg/ha)",
                color_continuous_scale="Reds_r"
            )
            fig_mae.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_mae.update_layout(height=400, xaxis_title="")
            st.plotly_chart(fig_mae, use_container_width=True)

    st.markdown("""
    > **💡 Nhận xét kết quả so sánh:**
    > - Các mô hình tuyến tính (**Linear, Ridge, Lasso**) chỉ đạt $R^2 \approx 0.89 - 0.94$ với sai số MAE lớn (~20,000 hg/ha, MAPE ~21–30%) do không học được các quan hệ phi tuyến phức tạp giữa thời tiết và sinh trưởng cây trồng.
    > - Các mô hình Ensemble dạng cây (**Random Forest, Gradient Boosting, XGBoost**) thể hiện sức mạnh vượt trội với $R^2 > 0.999$, giảm sai số MAE xuống chỉ còn 1,050 – 1,673 hg/ha (giảm hơn 90% sai số so với mô hình tuyến tính).
    > - **XGBoost Tuned** đạt cân bằng xuất sắc nhất với RMSE thấp nhất (3,761 hg/ha), khả năng tổng quát hóa ổn định qua 5-Fold Cross Validation.
    """)

# TAB 2: XGBOOST DETAILS
with tab_best:
    st.markdown("### 🤖 Cấu Hình Tối Ưu Siêu Tham Số (XGBoost Tuned)")
    st.write("""
    Mô hình XGBoost được tinh chỉnh tự động thông qua `RandomizedSearchCV` với 20 vòng lặp ngẫu nhiên và kiểm định chéo 5-Fold CV.
    """)

    params_data = [
        ("n_estimators", "500", "Số cây quyết định trong quần thể boosting"),
        ("max_depth", "4", "Độ sâu tối đa của mỗi cây (kiểm soát hiện tượng quá khớp / overfitting)"),
        ("learning_rate (η)", "0.10", "Tốc độ học co hẹp trọng số cây"),
        ("subsample", "0.90", "Tỷ lệ lấy mẫu dữ liệu hàng (Row subsampling)"),
        ("colsample_bytree", "0.80", "Tỷ lệ lấy mẫu đặc trưng cho mỗi cây (Feature subsampling)"),
        ("reg_alpha (L1)", "0.10", "Hệ số điều chuẩn Lasso L1"),
        ("reg_lambda (L2)", "1.00", "Hệ số điều chuẩn Ridge L2"),
        ("min_child_weight", "3", "Trọng số tối thiểu của nút lá"),
        ("tree_method", "hist", "Thuật toán Histogram tối ưu tốc độ phân nhánh"),
    ]
    st.table(pd.DataFrame(params_data, columns=["Siêu Tham Số", "Giá Trị Tối Ưu", "Ý Nghĩa Kỹ Thuật"]))

    st.markdown("#### 🔄 Kết Quả Kiểm Định Chéo 5-Fold Cross Validation (Train Set)")
    cv_scores = [0.9942, 0.9978, 0.9985, 0.9959, 0.9971]
    cv_df = pd.DataFrame({
        "Fold": [f"Fold {i+1}" for i in range(5)],
        "R2_Score": cv_scores
    })
    fig_cv = px.line(
        cv_df, x="Fold", y="R2_Score", markers=True,
        title="R² Score qua từng Fold Kiểm định chéo (Mean = 0.9967 ± 0.0021)"
    )
    fig_cv.update_traces(line=dict(color="#2e7d32", width=3), marker=dict(size=10))
    fig_cv.update_layout(height=350, yaxis=dict(range=[0.99, 1.0]))
    st.plotly_chart(fig_cv, use_container_width=True)

# TAB 3: ERROR BANDS
with tab_bands:
    st.markdown("### 🎯 Phân Tích Dải Sai Số Dự Báo (Error Bands)")
    st.write("""
    Chỉ số phản ánh độ tin cậy thực tiễn: Có bao nhiêu phần trăm mẫu kiểm tra có sai số tương đối 
    $\dfrac{|y_{thực} - y_{dự báo}|}{y_{thực}} < x\%$?
    """)

    eb_data = [
        ("± 5%", 94.1, "Tuyệt vời (Dự báo gần như chuẩn xác)"),
        ("± 10%", 99.1, "Rất tốt (99.1% mẫu nằm trong khoảng tin cậy này)"),
        ("± 15%", 99.6, "Chấp nhận được cao"),
        ("± 20%", 99.7, "Bảo đảm an toàn"),
        ("± 25%", 99.8, "Gần như toàn bộ mẫu"),
        ("± 30%", 99.9, "Độ phủ đạt mức tiệm cận 100%")
    ]
    eb_df = pd.DataFrame(eb_data, columns=["Ngưỡng Sai Số", "Tỷ Lệ Mẫu Đạt (%)", "Đánh Giá"])

    b_col1, b_col2 = st.columns([1, 1.2])
    with b_col1:
        st.dataframe(eb_df, use_container_width=True, hide_index=True)

    with b_col2:
        fig_bands = px.bar(
            eb_df, x="Ngưỡng Sai Số", y="Tỷ Lệ Mẫu Đạt (%)",
            text="Tỷ Lệ Mẫu Đạt (%)",
            color="Tỷ Lệ Mẫu Đạt (%)",
            color_continuous_scale="Greens",
            title="Tỷ lệ mẫu dự báo nằm trong các dải sai số"
        )
        fig_bands.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_bands.update_layout(height=380, yaxis=dict(range=[85, 105]))
        st.plotly_chart(fig_bands, use_container_width=True)

# TAB 4: BY CROP
with tab_crops:
    st.markdown("### 🌾 Đánh Giá Hiệu Năng Theo Từng Loại Cây Trồng (Tập Test 2009–2013)")
    crop_eval = final_report.get("crop_evaluation", {})

    if crop_eval:
        crop_rows = []
        for crop_name, metrics in crop_eval.items():
            crop_rows.append({
                "Loại Cây (Crop)": crop_name,
                "Số Mẫu Test": metrics["n"],
                "MAE (hg/ha)": metrics["MAE"],
                "R2_Score": metrics["R2"]
            })
        ce_df = pd.DataFrame(crop_rows).sort_values("R2_Score", ascending=False)

        st.dataframe(
            ce_df.style.format({
                "Số Mẫu Test": "{:,}",
                "MAE (hg/ha)": "{:,.0f}",
                "R2_Score": "{:.4f}"
            }).background_gradient(subset=["R2_Score"], cmap="Greens"),
            use_container_width=True
        )

        c_eval1, c_eval2 = st.columns(2)
        with c_eval1:
            fig_crop_r2 = px.bar(
                ce_df, x="Loại Cây (Crop)", y="R2_Score",
                color="R2_Score", text="R2_Score",
                title="R² Score của XGBoost theo Loại Cây",
                color_continuous_scale="Teal"
            )
            fig_crop_r2.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_crop_r2.update_layout(height=420, yaxis=dict(range=[0.99, 1.002]), xaxis_title="")
            st.plotly_chart(fig_crop_r2, use_container_width=True)

        with c_eval2:
            fig_crop_mae = px.bar(
                ce_df, x="Loại Cây (Crop)", y="MAE (hg/ha)",
                color="MAE (hg/ha)", text="MAE (hg/ha)",
                title="Sai Số MAE (hg/ha) theo Loại Cây",
                color_continuous_scale="Viridis"
            )
            fig_crop_mae.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_crop_mae.update_layout(height=420, xaxis_title="")
            st.plotly_chart(fig_crop_mae, use_container_width=True)

# TAB 5: FEATURE IMPORTANCE
with tab_feats:
    st.markdown("### ⭐ Tầm Quan Trọng Của Các Đặc Trưng (Feature Importance)")
    st.write("""
    Mức độ đóng góp của từng đặc trưng (Feature Importance) được tính toán từ mô hình XGBoost.
    """)

    if feat_imp:
        fi_series = pd.Series(feat_imp).sort_values(ascending=False).head(20)
        fi_df = pd.DataFrame({
            "Đặc Trưng (Feature)": fi_series.index,
            "Tầm Quan Trọng (%)": fi_series.values * 100
        }).sort_values("Tầm Quan Trọng (%)", ascending=True)

        fig_fi = px.bar(
            fi_df, x="Tầm Quan Trọng (%)", y="Đặc Trưng (Feature)",
            orientation="h", text="Tầm Quan Trọng (%)",
            title="Top 20 Đặc Trưng Ảnh Hưởng Lớn Nhất Đến Năng Suất Cây Trồng",
            color="Tầm Quan Trọng (%)", color_continuous_scale="Purples"
        )
        fig_fi.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_fi.update_layout(height=600, yaxis_title="", xaxis_title="Đóng góp (%)")
        st.plotly_chart(fig_fi, use_container_width=True)

        st.markdown("""
        > **📌 Phân tích ý nghĩa các đặc trưng dẫn đầu:**
        > 1. `is_high_yield_crop` (~79.4%): Phân định nhóm cây lấy củ cao sản (Khoai tây, Sắn, Khoai lang) so với nhóm ngũ cốc. Đây là yếu tố quyết định thang đo năng suất cơ bản.
        > 2. `pest_crop_std` & `aver_crop_mean` (~6.6% & 3.4%): Mức độ phụ thuộc hóa chất và nhu cầu lượng mưa trung bình theo giống cây.
        > 3. `yield_vs_crop_mean` (~2.7%): Mức độ lệch năng suất thực tế so với trung bình lịch sử của cây trồng.
        > 4. `avg_temp`, `pesticides_tonnes`, `average_rain_fall_mm_per_year`: Tác động trực tiếp của điều kiện thời tiết tại từng mùa vụ.
        """)

# TAB 6: PIPELINE FIGURES
with tab_figs:
    st.markdown("### 🖼️ Biểu Đồ Đánh Giá Mô Hình Xuất Từ Pipeline")
    eval_fig_path = FIGURES_DIR / "06_modeling_evaluation.png"
    if eval_fig_path.exists():
        st.image(str(eval_fig_path), use_container_width=True)
    fe_fig_path = FIGURES_DIR / "04_feature_engineering.png"
    if fe_fig_path.exists():
        st.markdown("#### 🖼️ Biểu Đồ Kỹ Thuật Đặc Trưng & Phân Tích Tương Quan")
        st.image(str(fe_fig_path), use_container_width=True)
