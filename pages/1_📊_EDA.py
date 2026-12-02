import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui_helpers import (
    apply_custom_css, render_sidebar, load_processed_df, FIGURES_DIR
)

st.set_page_config(
    page_title="Khám Phá Dữ Liệu (EDA) | Đề Tài 7",
    page_icon="📊",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.title("📊 Phân Tích Khám Phá Dữ Liệu (EDA)")
st.markdown("Trực quan hóa phân bố năng suất, xu hướng thời gian 24 năm và tương quan với các yếu tố khí hậu, hóa chất.")

df = load_processed_df()
if df.empty:
    st.error("Không tìm thấy dữ liệu `data/processed/crop_yield_processed.csv`.")
    st.stop()

# -------------------------------------------------------------
# INTERACTIVE FILTERS
# -------------------------------------------------------------
with st.expander("🔍 **Bộ Lọc Dữ Liệu Tương Tác**", expanded=True):
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        all_crops = sorted(df["Item"].unique().tolist())
        selected_crops = st.multiselect("Chọn loại cây trồng:", options=all_crops, default=all_crops[:4])
    with f_col2:
        all_areas = sorted(df["Area"].unique().tolist())
        selected_areas = st.multiselect("Chọn quốc gia (để trống = tất cả):", options=all_areas, default=[])
    with f_col3:
        min_year = int(df["Year"].min())
        max_year = int(df["Year"].max())
        year_range = st.slider("Khoảng năm quan sát:", min_value=min_year, max_value=max_year, value=(min_year, max_year))

# Filter data
filtered_df = df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])]
if selected_crops:
    filtered_df = filtered_df[filtered_df["Item"].isin(selected_crops)]
if selected_areas:
    filtered_df = filtered_df[filtered_df["Area"].isin(selected_areas)]

# Quick Filter KPIs
st.markdown("#### 📌 Chỉ Số Thống Kê Nhanh (Dữ liệu đã lọc)")
kp1, kp2, kp3, kp4, kp5 = st.columns(5)
with kp1:
    st.metric("Số lượng mẫu", f"{len(filtered_df):,}")
with kp2:
    mean_yield = filtered_df["hg/ha_yield"].mean() if not filtered_df.empty else 0
    st.metric("Năng suất TB", f"{mean_yield:,.0f} hg/ha", f"~{mean_yield*0.0001:.2f} tấn/ha")
with kp3:
    mean_rain = filtered_df["average_rain_fall_mm_per_year"].mean() if not filtered_df.empty else 0
    st.metric("Lượng mưa TB", f"{mean_rain:,.0f} mm/năm")
with kp4:
    mean_temp = filtered_df["avg_temp"].mean() if not filtered_df.empty else 0
    st.metric("Nhiệt độ TB", f"{mean_temp:.1f} °C")
with kp5:
    mean_pest = filtered_df["pesticides_tonnes"].mean() if not filtered_df.empty else 0
    st.metric("Thuốc trừ sâu TB", f"{mean_pest:,.0f} tấn")

st.write("")

# -------------------------------------------------------------
# TABS
# -------------------------------------------------------------
tab_dist, tab_time, tab_crop_area, tab_corr, tab_figs = st.tabs([
    "📈 Phân Bố Năng Suất",
    "⏳ Chuỗi Thời Gian",
    "🌱 Cây Trồng & Quốc Gia",
    "🌡️ Tương Quan Khí Hậu",
    "🖼️ Biểu Đồ Gốc Pipeline"
])

# TAB 1: DISTRIBUTION
with tab_dist:
    st.markdown("### 📊 Phân Bố Biến Mục Tiêu: Năng Suất (hg/ha) & Log(Yield)")
    st.write("""
    Năng suất cây trồng trong tự nhiên có độ lệch phải (skewness) rất lớn do có sự chênh lệch tự nhiên 
    giữa nhóm cây lấy củ cao sản (Khoai tây, Sắn, Khoai lang đạt 200,000–300,000 hg/ha) và nhóm ngũ cốc (Lúa mì, Đậu tương, Ngô đạt 20,000–60,000 hg/ha).
    Việc áp dụng phép biến đổi log (`log1p`) giúp phân bố chuẩn hơn, ổn định phương sai cho các thuật toán học máy.
    """)

    c1, c2 = st.columns(2)
    with c1:
        fig_hist_raw = px.histogram(
            filtered_df, x="hg/ha_yield", color="Item",
            nbins=50, marginal="box",
            title="Phân bố Năng suất Gốc (hg/ha)",
            color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig_hist_raw.update_layout(height=420)
        st.plotly_chart(fig_hist_raw, use_container_width=True)

    with c2:
        filtered_df["log_yield_calc"] = np.log1p(filtered_df["hg/ha_yield"])
        fig_hist_log = px.histogram(
            filtered_df, x="log_yield_calc", color="Item",
            nbins=50, marginal="box",
            title="Phân bố Năng suất sau Log Transform (log_yield)",
            color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig_hist_log.update_layout(height=420)
        st.plotly_chart(fig_hist_log, use_container_width=True)

    st.markdown("#### 📦 Boxplot So Sánh Năng Suất Từng Loại Cây Trồng")
    fig_box = px.box(
        filtered_df, x="Item", y="hg/ha_yield", color="Item",
        points="outliers",
        title="Biểu đồ hộp (Boxplot) Năng suất theo Loại Cây",
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    fig_box.update_layout(height=450, xaxis_title="", yaxis_title="Năng suất (hg/ha)")
    st.plotly_chart(fig_box, use_container_width=True)

# TAB 2: TIME SERIES
with tab_time:
    st.markdown("### ⏳ Phân Tích Xu Hướng Chuỗi Thời Gian 1990 – 2013")
    st.write("""
    Qua 24 năm theo dõi (1990–2013), năng suất nông nghiệp toàn cầu có xu hướng tăng trưởng tuyến tính rõ rệt 
    nhờ vào tiến bộ khoa học kỹ thuật, giống lai mới và cơ giới hóa nông nghiệp.
    """)

    yearly_all = df.groupby("Year")["hg/ha_yield"].mean().reset_index()
    coef = np.polyfit(yearly_all["Year"], yearly_all["hg/ha_yield"], 1)
    yearly_all["Trend"] = np.polyval(coef, yearly_all["Year"])

    fig_trend_all = go.Figure()
    fig_trend_all.add_trace(go.Scatter(
        x=yearly_all["Year"], y=yearly_all["hg/ha_yield"],
        mode="lines+markers", name="Năng suất TB thực tế",
        line=dict(color="#2e7d32", width=3), marker=dict(size=8)
    ))
    fig_trend_all.add_trace(go.Scatter(
        x=yearly_all["Year"], y=yearly_all["Trend"],
        mode="lines", name=f"Đường xu thế ({coef[0]:+.0f} hg/ha/năm)",
        line=dict(color="#e65100", width=2, dash="dash")
    ))
    fig_trend_all.update_layout(
        title="Xu Hướng Tăng Trưởng Năng Suất Trung Bình Toàn Cầu (1990–2013)",
        xaxis_title="Năm", yaxis_title="Năng suất (hg/ha)", height=420
    )
    st.plotly_chart(fig_trend_all, use_container_width=True)

    st.markdown("#### 🌾 Xu Hướng Năng Suất Theo Từng Loại Cây Trồng")
    yearly_crop = filtered_df.groupby(["Year", "Item"])["hg/ha_yield"].mean().reset_index()
    fig_trend_crops = px.line(
        yearly_crop, x="Year", y="hg/ha_yield", color="Item",
        markers=True, title="Biến thiên năng suất theo năm của các loại cây đã chọn",
        color_discrete_sequence=px.colors.qualitative.Dark24
    )
    fig_trend_crops.update_layout(height=450, xaxis_title="Năm", yaxis_title="Năng suất (hg/ha)")
    st.plotly_chart(fig_trend_crops, use_container_width=True)

# TAB 3: CROPS & COUNTRIES
with tab_crop_area:
    st.markdown("### 🌱 Năng Suất Bình Quân Theo Loại Cây Trồng & Quốc Gia")
    c_a1, c_a2 = st.columns(2)
    with c_a1:
        crop_avg = df.groupby("Item")["hg/ha_yield"].mean().sort_values(ascending=True).reset_index()
        fig_bar_crops = px.bar(
            crop_avg, x="hg/ha_yield", y="Item", orientation="h",
            text="hg/ha_yield",
            title="Năng Suất Trung Bình Theo Loại Cây (Toàn Tập Dữ Liệu)",
            color="hg/ha_yield", color_continuous_scale="Viridis"
        )
        fig_bar_crops.update_traces(texttemplate="%{text:,.0f} hg/ha", textposition="outside")
        fig_bar_crops.update_layout(height=450, yaxis_title="", xaxis_title="hg/ha")
        st.plotly_chart(fig_bar_crops, use_container_width=True)

    with c_a2:
        top_areas = df.groupby("Area")["hg/ha_yield"].mean().sort_values(ascending=False).head(15).reset_index()
        fig_bar_areas = px.bar(
            top_areas, x="hg/ha_yield", y="Area", orientation="h",
            text="hg/ha_yield",
            title="Top 15 Quốc Gia Có Năng Suất Trung Bình Cao Nhất",
            color="hg/ha_yield", color_continuous_scale="Tealgrn"
        )
        fig_bar_areas.update_traces(texttemplate="%{text:,.0f} hg/ha", textposition="outside")
        fig_bar_areas.update_layout(height=450, yaxis_title="", xaxis_title="hg/ha")
        st.plotly_chart(fig_bar_areas, use_container_width=True)

# TAB 4: CLIMATE CORRELATION
with tab_corr:
    st.markdown("### 🌡️ Tương Quan Giữa Năng Suất Và Các Yếu Tố Khí Hậu, Hóa Chất")
    st.write("""
    Khám phá mối liên hệ phi tuyến giữa các biến thời tiết (Lượng mưa, Nhiệt độ), đầu vào nông nghiệp (Thuốc trừ sâu) và sản lượng thu hoạch.
    """)

    sample_size = min(3000, len(filtered_df))
    sample_df = filtered_df.sample(sample_size, random_state=42) if len(filtered_df) > sample_size else filtered_df

    sc1, sc2 = st.columns(2)
    with sc1:
        fig_sc_rain = px.scatter(
            sample_df, x="average_rain_fall_mm_per_year", y="hg/ha_yield",
            color="Item", opacity=0.7,
            title="Lượng mưa (mm/năm) vs Năng suất",
            color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig_sc_rain.update_layout(height=380, xaxis_title="Lượng mưa (mm/năm)", yaxis_title="Năng suất (hg/ha)")
        st.plotly_chart(fig_sc_rain, use_container_width=True)

    with sc2:
        fig_sc_temp = px.scatter(
            sample_df, x="avg_temp", y="hg/ha_yield",
            color="Item", opacity=0.7,
            title="Nhiệt độ trung bình (°C) vs Năng suất",
            color_discrete_sequence=px.colors.qualitative.Dark24
        )
        fig_sc_temp.update_layout(height=380, xaxis_title="Nhiệt độ (°C)", yaxis_title="Năng suất (hg/ha)")
        st.plotly_chart(fig_sc_temp, use_container_width=True)

    st.markdown("#### 🧪 Lượng Thuốc Trừ Sâu (Pesticides Tonnes) vs Năng Suất")
    fig_sc_pest = px.scatter(
        sample_df, x="pesticides_tonnes", y="hg/ha_yield",
        color="Item", size="average_rain_fall_mm_per_year", opacity=0.65,
        title="Thuốc trừ sâu (tấn) vs Năng suất (Kích thước bóng = Lượng mưa)",
        color_discrete_sequence=px.colors.qualitative.Safe
    )
    fig_sc_pest.update_layout(height=420, xaxis_title="Thuốc trừ sâu (tấn)", yaxis_title="Năng suất (hg/ha)")
    st.plotly_chart(fig_sc_pest, use_container_width=True)

    # Correlation Matrix
    num_cols = ["hg/ha_yield", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"]
    corr_matrix = filtered_df[num_cols].corr()
    fig_heatmap = px.imshow(
        corr_matrix, text_auto=".3f",
        title="Ma Trận Hệ Số Tương Quan Tuyến Tính (Pearson Correlation)",
        color_continuous_scale="RdBu_r", aspect="auto"
    )
    fig_heatmap.update_layout(height=380)
    st.plotly_chart(fig_heatmap, use_container_width=True)

# TAB 5: PIPELINE FIGURES
with tab_figs:
    st.markdown("### 🖼️ Các Biểu Đồ EDA Đã Được Xuất Từ Pipeline")
    eda_figs = [
        ("02_yield_distribution.png", "Phân Bố Năng Suất Gốc & Log Transform"),
        ("02_time_series.png", "Xu Hướng Năng Suất Chuỗi Thời Gian 1990–2013"),
        ("02_by_crop.png", "So Sánh Năng Suất Giữa Các Loại Cây Trồng"),
        ("02_by_country.png", "So Sánh Năng Suất Theo Quốc Gia"),
        ("02_correlation.png", "Ma Trận Tương Quan Biến Khí Hậu & Nông Nghiệp")
    ]
    for filename, caption in eda_figs:
        p = FIGURES_DIR / filename
        if p.exists():
            st.markdown(f"#### 📌 {caption}")
            st.image(str(p), use_container_width=True)
            st.write("---")
