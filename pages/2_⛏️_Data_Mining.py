import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui_helpers import (
    apply_custom_css, render_sidebar, load_apriori_rules,
    load_cluster_summary, load_processed_df, FIGURES_DIR
)

st.set_page_config(
    page_title="Khai Phá Dữ Liệu (Mining) | CO3029",
    page_icon="⛏️",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.title("⛏️ Khai Phá Dữ Liệu (Data Mining)")
st.markdown("Khám phá tri thức nông nghiệp qua **Luật Kết Hợp Apriori** và **Phân Cụm Vùng Trồng K-Means**.")

apriori_data = load_apriori_rules()
cluster_data = load_cluster_summary()
df = load_processed_df()

tab_apriori, tab_kmeans = st.tabs([
    "📜 Luật Kết Hợp (Apriori)",
    "🎯 Phân Cụm Vùng Canh Tác (K-Means)"
])

# =============================================================
# TAB 1: APRIORI
# =============================================================
with tab_apriori:
    st.markdown("### 📜 Khai Phá Luật Kết Hợp (Association Rules — Apriori)")
    st.write("""
    Mục tiêu: Tìm các tổ hợp điều kiện canh tác (Loại cây + Lượng mưa + Nhiệt độ + Thuốc trừ sâu) 
    dẫn đến xác suất cao đạt **Năng suất Cao (yield_High)** hoặc rơi vào **Năng suất Thấp (yield_Low)**.
    Các ngưỡng tham số thiết lập trong pipeline: `min_support = 4%`, `min_confidence = 45%`.
    """)

    # Metrics
    tot_rules = apriori_data.get("total", 67)
    high_rules = apriori_data.get("rules_high_yield", 9)
    low_rules = apriori_data.get("rules_low_yield", 6)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Tổng số luật tìm thấy", tot_rules)
    with m2:
        st.metric("Luật → Năng suất Cao (High)", high_rules, "Confidence lên tới 100%")
    with m3:
        st.metric("Luật → Năng suất Thấp (Low)", low_rules, "Nguy cơ suy giảm sản lượng")
    with m4:
        st.metric("Lift tối đa đạt được", "3.87", "Độ tương quan rất mạnh (> 1)")

    st.write("")

    # Convert rules to DataFrame
    rules_list = apriori_data.get("top50", [])
    if rules_list:
        parsed_rules = []
        for r in rules_list:
            ante = ", ".join(r["antecedents"])
            cons = ", ".join(r["consequents"])
            parsed_rules.append({
                "Tiền đề (Antecedents)": ante,
                "Hệ quả (Consequents)": cons,
                "Support": r["support"],
                "Confidence": r["confidence"],
                "Lift": r["lift"],
                "Is_High_Yield": "yield_High" in cons,
                "Is_Low_Yield": "yield_Low" in cons
            })
        rules_df = pd.DataFrame(parsed_rules)

        # Filters for rules
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            rule_filter = st.radio(
                "Lọc theo hệ quả mong muốn:",
                options=["Tất cả luật", "Chỉ luật Năng suất Cao (High Yield)", "Chỉ luật Năng suất Thấp (Low Yield)"],
                horizontal=True
            )
        with col_f2:
            min_conf = st.slider("Ngưỡng Confidence tối thiểu:", min_value=0.45, max_value=1.0, value=0.50, step=0.05)
        with col_f3:
            min_lift = st.slider("Ngưỡng Lift tối thiểu:", min_value=1.0, max_value=4.0, value=1.0, step=0.2)

        # Apply filter
        view_df = rules_df[(rules_df["Confidence"] >= min_conf) & (rules_df["Lift"] >= min_lift)]
        if rule_filter == "Chỉ luật Năng suất Cao (High Yield)":
            view_df = view_df[view_df["Is_High_Yield"]]
        elif rule_filter == "Chỉ luật Năng suất Thấp (Low Yield)":
            view_df = view_df[view_df["Is_Low_Yield"]]

        st.markdown(f"#### 🔍 Tìm thấy {len(view_df)} luật phù hợp tiêu chí")

        # Interactive Scatter Plot: Support vs Confidence vs Lift
        fig_rules = px.scatter(
            rules_df, x="Support", y="Confidence",
            size="Lift", color="Lift",
            hover_data=["Tiền đề (Antecedents)", "Hệ quả (Consequents)"],
            title="Biểu đồ phân tán Luật kết hợp (Support vs Confidence, Màu sắc & Kích thước = Lift)",
            color_continuous_scale="Turbo"
        )
        fig_rules.update_layout(height=420)
        st.plotly_chart(fig_rules, use_container_width=True)

        # Table of rules
        st.dataframe(
            view_df[["Tiền đề (Antecedents)", "Hệ quả (Consequents)", "Support", "Confidence", "Lift"]].style.format({
                "Support": "{:.4f}",
                "Confidence": "{:.2%}",
                "Lift": "{:.2f}"
            }).background_gradient(subset=["Lift"], cmap="YlGn"),
            use_container_width=True
        )

        st.markdown("""
        > **💡 Nhận xét then chốt từ luật kết hợp Apriori:**
        > - **Khoai tây (Potatoes)** xuất hiện áp đảo trong các luật năng suất cao. Khi trồng khoai tây trong điều kiện khí hậu lạnh (`temp_Cold`) hoặc khô ráo (`rain_Dry`) với lượng thuốc trừ sâu cao/trung bình (`pest_HighPest`), xác suất đạt năng suất cao là **từ 96.4% đến 100%** (Lift $\approx 3.0$).
        > - Ngược lại, năng suất thấp xuất hiện chủ yếu ở các loại ngũ cốc (ngô, lúa miến) khi gặp điều kiện thiếu phân bón hoặc sâu bệnh mà không được kiểm soát.
        """)

# =============================================================
# TAB 2: K-MEANS CLUSTERING
# =============================================================
with tab_kmeans:
    st.markdown("### 🎯 Phân Cụm Vùng Canh Tác (K-Means Clustering)")
    st.write("""
    Mục tiêu: Gom 28,242 quan sát thành các cụm đặc trưng theo 4 chiều dữ liệu chuẩn hóa:
    `[hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp]`.
    Phương pháp xác định số cụm tối ưu: **Elbow Method (Inertia)** và **Silhouette Score**.
    """)

    k_val = cluster_data.get("k", 5)
    sil_val = cluster_data.get("silhouette", 0.3347)

    ck1, ck2, ck3 = st.columns(3)
    with ck1:
        st.metric("Số cụm tối ưu (K)", k_val)
    with ck2:
        st.metric("Silhouette Score", f"{sil_val:.4f}", "Độ phân tách cụm tốt")
    with ck3:
        st.metric("Thuật toán", "K-Means (k-means++)", "Chuẩn hóa StandardScaler")

    st.write("")

    # Cluster profiles table
    clusters_list = cluster_data.get("clusters", [])
    if clusters_list:
        c_rows = []
        for c in clusters_list:
            c_rows.append({
                "Cụm (Cluster)": f"Cụm {c['cluster']}",
                "Số Mẫu": c["n"],
                "Năng Suất TB (hg/ha)": c["yield_mean"],
                "Lượng Mưa TB (mm)": c["rain_mean"],
                "Nhiệt Độ TB (°C)": c["temp_mean"],
                "Thuốc Trừ Sâu TB (tấn)": c["pest_mean"],
                "Cây Trồng Đại Diện": ", ".join(c.get("top_crops", [])),
                "Quốc Gia Đại Diện": ", ".join(c.get("top_areas", []))
            })
        c_df = pd.DataFrame(c_rows)

        st.markdown("#### 📋 Bảng Hồ Sơ Chi Tiết 5 Cụm Canh Tác")
        st.dataframe(
            c_df.style.format({
                "Số Mẫu": "{:,}",
                "Năng Suất TB (hg/ha)": "{:,.0f}",
                "Lượng Mưa TB (mm)": "{:,.0f}",
                "Nhiệt Độ TB (°C)": "{:.2f}",
                "Thuốc Trừ Sâu TB (tấn)": "{:,.1f}"
            }).background_gradient(subset=["Năng Suất TB (hg/ha)"], cmap="Greens"),
            use_container_width=True
        )

        # Bar charts comparing clusters
        st.markdown("#### 📊 So Sánh Các Chỉ Số Khí Hậu & Năng Suất Giữa 5 Cụm")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            fig_c_yield = px.bar(
                c_df, x="Cụm (Cluster)", y="Năng Suất TB (hg/ha)",
                color="Năng Suất TB (hg/ha)", text="Năng Suất TB (hg/ha)",
                title="Năng Suất Trung Bình giữa các Cụm",
                color_continuous_scale="Viridis"
            )
            fig_c_yield.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
            fig_c_yield.update_layout(height=380)
            st.plotly_chart(fig_c_yield, use_container_width=True)

        with col_c2:
            fig_c_climate = px.bar(
                c_df, x="Cụm (Cluster)", y=["Lượng Mưa TB (mm)", "Thuốc Trừ Sâu TB (tấn)"],
                barmode="group", title="Lượng Mưa & Lượng Thuốc Trừ Sâu giữa các Cụm"
            )
            fig_c_climate.update_layout(height=380)
            st.plotly_chart(fig_c_climate, use_container_width=True)

        st.markdown("""
        ### 🏷️ Đặc Trưng Sinh Thái Canh Tác Của Từng Cụm:
        - **Cụm 0 (Thâm canh hóa chất cao - Brazil):** Thuốc trừ sâu cực lớn (>300,000 tấn), nhiệt độ ấm 22.7°C, mưa vừa 1,761 mm. Đại diện: Sắn, Ngô, Khoai tây.
        - **Cụm 1 (Vùng cao sản cây lấy củ - Ấn Độ, Nhật Bản, Mexico):** Năng suất cao vượt trội đạt **245,212 hg/ha** (~24.5 tấn/ha), lượng mưa ôn hòa (929 mm), nhiệt độ 19.3°C. Chủ đạo: Khoai tây, Khoai lang.
        - **Cụm 2 (Vùng ôn đới lạnh - Nhật Bản, Canada, Úc):** Nhiệt độ thấp (12.4°C), mưa thấp (801 mm), năng suất trung bình 51,119 hg/ha. Thích hợp cho Lúa mì, Đậu tương.
        - **Cụm 3 (Vùng nhiệt đới mưa lớn - Brazil, Indonesia, Ecuador):** Lượng mưa cao kỷ lục (2,206 mm), nóng ẩm (24.5°C). Thích hợp cho Lúa gạo, Sắn, Ngô.
        - **Cụm 4 (Vùng bán khô hạn nóng - Ấn Độ, Pakistan, Mexico):** Mưa thấp (816 mm), nóng (24.0°C), năng suất thấp nhất (36,524 hg/ha). Cây trồng: Ngô, Lúa miến chịu hạn, Lúa mì.
        """)

    # Pipeline official figure
    fig_mining_path = FIGURES_DIR / "05_mining.png"
    if fig_mining_path.exists():
        st.markdown("#### 🖼️ Biểu Đồ Khai Phá Dữ Liệu (Elbow, Silhouette, Apriori & K-Means Clusters)")
        st.image(str(fig_mining_path), use_container_width=True)
