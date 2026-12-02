import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from src.ui_helpers import (
    apply_custom_css, render_sidebar, load_meta, load_final_report,
    load_processed_df, load_model_comparison, FIGURES_DIR
)

st.set_page_config(
    page_title="Dự Báo Năng Suất Cây Trồng | CO3029",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
render_sidebar()

# Banner Header
st.markdown("""
<div class="header-banner">
    <h1>🌾 HỆ THỐNG DỰ BÁO NĂNG SUẤT CÂY TRỒNG</h1>
    <p>Học phần CO3029 — Khai phá dữ liệu | Đề tài: Dự báo Năng suất cây trồng | Nguyễn Trí Thành — 2313127 — L01</p>
</div>
""", unsafe_allow_html=True)

# Load data and reports
meta = load_meta()
report = load_final_report()
df = load_processed_df()
models_cmp = load_model_comparison()

# Row 1: KPI Metrics
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
with kpi1:
    st.markdown("""
    <div class="metric-card">
        <h4>Tập Mẫu Dữ Liệu</h4>
        <div class="val">28,242</div>
        <div class="sub">1990 – 2013 (24 năm)</div>
    </div>
    """, unsafe_allow_html=True)

with kpi2:
    st.markdown("""
    <div class="metric-card">
        <h4>Phạm Vi Địa Lý</h4>
        <div class="val">101</div>
        <div class="sub">Quốc gia trên toàn cầu</div>
    </div>
    """, unsafe_allow_html=True)

with kpi3:
    st.markdown("""
    <div class="metric-card">
        <h4>Loại Cây Trồng</h4>
        <div class="val">10</div>
        <div class="sub">Cây lương thực chủ lực</div>
    </div>
    """, unsafe_allow_html=True)

with kpi4:
    metrics = report.get("metrics", {}) if isinstance(report.get("metrics"), dict) else report.get("best_model", {})
    best_r2 = metrics.get("R2", 0.9991)
    st.markdown(f"""
    <div class="metric-card">
        <h4>R² Mô Hình Tốt Nhất</h4>
        <div class="val">{best_r2:.4f}</div>
        <div class="sub">XGBoost (Tuned)</div>
    </div>
    """, unsafe_allow_html=True)

with kpi5:
    best_mae = metrics.get("MAE", 1673)
    st.markdown(f"""
    <div class="metric-card">
        <h4>Sai Số Tuyệt Đối</h4>
        <div class="val">{best_mae:,.0f}</div>
        <div class="sub">hg/ha (MAPE ~1.96%)</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# Main Tabs
tab_overview, tab_pipeline, tab_summary, tab_guide = st.tabs([
    "📋 Tổng Quan Đề Tài",
    "🔄 Kiến Trúc Pipeline",
    "📊 Tóm Tắt Kết Quả & Báo Cáo",
    "🧭 Hướng Dẫn Điều Hướng"
])

# TAB 1: OVERVIEW
with tab_overview:
    col_left, col_right = st.columns([1.2, 0.8])
    with col_left:
        st.markdown("### 🎯 Mục Tiêu & Đặt Vấn Đề")
        st.write("""
        Nông nghiệp là trụ cột an ninh lương thực toàn cầu nhưng đang đối mặt với những thách thức to lớn 
        từ biến đổi khí hậu, biến động lượng mưa và nhiệt độ cực đoan. Đề tài tập trung giải quyết bài toán:
        
        1. **Phân tích Khám phá (EDA):** Xác định sự biến thiên năng suất theo thời gian, vị trí địa lý và các điều kiện canh tác (mưa, nhiệt độ, thuốc trừ sâu).
        2. **Khai phá Luật kết hợp (Apriori):** Rút trích các luật kết hợp giữa các yếu tố canh tác dẫn tới ngưỡng năng suất cao (High Yield) hoặc thấp (Low Yield).
        3. **Phân cụm Vùng trồng (K-Means):** Gom cụm các quốc gia/khu vực có điều kiện khí hậu và năng suất tương đồng để đưa ra khuyến nghị canh tác chuyên biệt.
        4. **Mô hình Hóa Dự Báo (Supervised Learning):** Huấn luyện và tinh chỉnh 6 mô hình học máy (Linear, Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost) nhằm dự báo chính xác năng suất cây trồng theo điều kiện canh tác.
        5. **Xây dựng Ứng dụng Web tương tác (Streamlit):** Cung cấp giao diện trực quan hỗ trợ chuyên gia và người dùng tra cứu, phân tích và thực nghiệm dự báo tương tác.
        """)

        st.markdown("### 🌾 10 Loại Cây Trồng Khảo Sát")
        crops_list = [
            ("Khoai tây (Potatoes)", "Củ cao sản", "550 mm", "17°C"),
            ("Sắn (Cassava)", "Củ nhiệt đới", "1,200 mm", "28°C"),
            ("Khoai lang (Sweet potatoes)", "Củ dinh dưỡng", "900 mm", "25°C"),
            ("Củ từ / Củ mỡ (Yams)", "Củ nhiệt đới ẩm", "1,200 mm", "26°C"),
            ("Chuối lá (Plantains & others)", "Cây ăn quả/củ", "1,800 mm", "26°C"),
            ("Ngô (Maize)", "Ngũ cốc", "700 mm", "22°C"),
            ("Lúa gạo (Rice, paddy)", "Lương thực ngập nước", "1,500 mm", "27°C"),
            ("Lúa mì (Wheat)", "Ngũ cốc ôn đới", "450 mm", "15°C"),
            ("Đậu tương (Soybeans)", "Họ đậu", "600 mm", "24°C"),
            ("Kê / Cao lương (Sorghum)", "Ngũ cốc chịu hạn", "500 mm", "28°C"),
        ]
        crop_df = pd.DataFrame(crops_list, columns=["Tên Cây Trồng", "Nhóm", "Mưa Tối Ưu (FAO)", "Nhiệt Tối Ưu (FAO)"])
        st.dataframe(crop_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("### 🌍 Phân Bố Dữ Liệu Theo Loại Cây")
        if not df.empty:
            crop_counts = df["Item"].value_counts().reset_index()
            crop_counts.columns = ["Item", "Số mẫu"]
            fig_pie = px.pie(
                crop_counts, values="Số mẫu", names="Item",
                hole=0.45,
                color_discrete_sequence=px.colors.qualitative.Prism
            )
            fig_pie.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=340)
            st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown("### 📦 4 Bảng Dữ Liệu Gốc Kaggle")
        st.markdown("""
        - `yield.csv` (188,163 dòng): Sản lượng hg/ha từ FAOSTAT
        - `pesticides.csv` (103,315 dòng): Thuốc trừ sâu (tấn) sử dụng theo năm
        - `rainfall.csv` (148,593 dòng): Lượng mưa trung bình năm (mm)
        - `temperature.csv` (75,171 dòng): Nhiệt độ trung bình năm (°C)
        """)

# TAB 2: PIPELINE
with tab_pipeline:
    st.markdown("### 🏗️ Quy Trình Xử Lý Pipeline Khép Kín")
    st.write("""
    Toàn bộ hệ thống được xây dựng theo kiến trúc mô-đun hóa, tách biệt giữa tầng nạp dữ liệu (`src/data`),
    kỹ thuật đặc trưng (`src/features`), khai phá dữ liệu (`src/mining`), huấn luyện mô hình (`src/models`) và đánh giá (`src/evaluation`).
    """)

    steps_data = [
        ("Giai đoạn 1", "01_data_preparation", "Ghép 4 nguồn dữ liệu thô (Yield, Pesticides, Rainfall, Temp) thành 1 bảng chuẩn hóa 28,242 dòng."),
        ("Giai đoạn 2", "02_eda", "Phân tích đơn biến, đa biến, tương quan Pearson/Spearman, phát hiện xu hướng chuỗi thời gian 24 năm."),
        ("Giai đoạn 3", "03_preprocessing", "Lọc outlier bằng IQR, xử lý missing values, mã hóa danh mục và phân nhóm biến (Categorization)."),
        ("Giai đoạn 4", "04_feature_engineering", "Sinh 44 đặc trưng: Biến tương tác, đa thức, chỉ số thích nghi FAO grow_score, stress hạn/úng/nhiệt, thống kê tổng hợp."),
        ("Giai đoạn 5", "05_mining", "Khai phá luật kết hợp Apriori (67 luật) và Phân cụm K-Means 5 vùng sinh thái canh tác."),
        ("Giai đoạn 6", "06_modeling_evaluation", "Huấn luyện 6 mô hình học máy, tinh chỉnh siêu tham số XGBoost bằng RandomizedSearchCV 5-fold CV."),
        ("Giai đoạn 7", "Streamlit Web UI", "Triển khai Dashboard tương tác, trực quan hóa và bộ công cụ dự đoán trực tuyến.")
    ]
    st.table(pd.DataFrame(steps_data, columns=["Giai đoạn", "Mô-đun Python", "Nội Dung Thực Hiện"]))

    fig_path = FIGURES_DIR / "01_data_overview.png"
    if fig_path.exists():
        st.markdown("#### 🖼️ Biểu Đồ Tổng Quan Dữ Liệu Từ Pipeline")
        st.image(str(fig_path), use_container_width=True)

# TAB 3: SUMMARY
with tab_summary:
    st.markdown("### 🏆 Bảng So Sánh Các Mô Hình Huấn Luyện")
    if models_cmp:
        cmp_df = pd.DataFrame(models_cmp)
        # Sắp xếp và định dạng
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

        # Bar chart comparison
        fig_cmp = px.bar(
            cmp_df, x="model", y="R2",
            color="R2",
            text="R2",
            title="So sánh R² giữa các mô hình (Tập Test 2009–2013)",
            color_continuous_scale="Greens"
        )
        fig_cmp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_cmp.update_layout(yaxis=dict(range=[0.85, 1.005]), height=380)
        st.plotly_chart(fig_cmp, use_container_width=True)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.markdown("#### 🎯 Kết Quả Khai Phá Dữ Liệu (Mining)")
        st.markdown("""
        - **Luật Apriori:** 67 luật hợp lệ được sinh ra với `min_support=4%`, `min_confidence=45%`.
        - **Luật dẫn tới Năng suất Cao (High Yield):** 9 luật (nổi bật với nhóm củ: Khoai tây, Sắn khi kết hợp nhiệt độ lạnh hoặc mưa khô hạn).
        - **Luật dẫn tới Năng suất Thấp (Low Yield):** 6 luật (liên quan đến ngũ cốc và điều kiện hạn/thuốc trừ sâu thấp).
        - **Phân cụm K-Means:** K=5 đạt Silhouette Score tối ưu **0.3347**.
        """)
    with col_s2:
        st.markdown("#### 📈 Độ Tin Cậy & Kiểm Định Tính Nhất Quán")
        st.markdown("""
        - **Chia tập dữ liệu theo thời gian:** Train (1990–2008: 21,991 mẫu), Test (2009–2013: 6,251 mẫu).
        - **Cross-Validation:** 5-Fold CV đạt $R^2 = 0.9967 \pm 0.0021$ (cực kỳ ổn định).
        - **Dải sai số (Error Bands):** 94.1% số mẫu dự báo có sai số dưới $\pm 5\%$, và 99.1% có sai số dưới $\pm 10\%$.
        - **Tính Nhất Quán:** Kết quả giữa Pipeline Python và Web UI Streamlit đạt độ khớp tuyệt đối 100%.
        """)

# TAB 4: NAVIGATION GUIDE
with tab_guide:
    st.markdown("### 🧭 Cấu Trúc Menu & Hướng Dẫn Sử Dụng")
    st.markdown("""
    Người dùng có thể chuyển đổi linh hoạt giữa các trang thông qua thanh điều hướng Sidebar ở góc trái:

    1. **📊 1_EDA:** Khám phá toàn diện phân bố năng suất, phân tích theo quốc gia, loại cây, xu hướng 24 năm và tương quan với lượng mưa, nhiệt độ, thuốc trừ sâu.
    2. **⛏️ 2_Data_Mining:** Tra cứu 67 luật kết hợp Apriori (lọc theo Support, Confidence, Lift) và phân tích 5 cụm sinh thái canh tác K-Means với biểu đồ tương tác 2D/3D.
    3. **⚙️ 3_Preprocessing_FeatureEngineering:** Xem quy trình lọc dữ liệu, Winsorize, mã hóa/rời rạc hóa, log-transform, danh sách 44 đặc trưng và điều kiện tối ưu theo loại cây.
    4. **📈 4_Model_Evaluation:** Bảng so sánh 6 mô hình, phân tích chi tiết XGBoost, đánh giá theo từng loại cây, độ quan trọng đặc trưng (Feature Importance) và dải sai số.
    5. **🔮 5_Prediction:** Form nhập liệu tương tác giúp người dùng chọn quốc gia, loại cây, năm, lượng mưa, thuốc trừ sâu, nhiệt độ để nhận ngay kết quả dự báo năng suất và khuyến nghị khí hậu FAO.
    """)

    st.info("💡 **Gợi ý:** Để thử nghiệm dự báo ngay, hãy bấm vào trang **5_🔮_Prediction** ở thanh bên trái!")
