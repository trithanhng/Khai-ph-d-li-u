import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from src.ui_helpers import (
    apply_custom_css, render_sidebar, load_processed_df,
    load_scaler_params, load_feature_importance, FIGURES_DIR
)

st.set_page_config(
    page_title="Tiền xử lý & Đặc trưng | CO3029",
    page_icon="⚙️",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.title("⚙️ Tiền xử lý Dữ liệu & Kỹ thuật Đặc trưng")
st.markdown(
    "Thực hiện đầy đủ các giai đoạn tiền xử lý và kỹ thuật đặc trưng: "
    "lọc dữ liệu, Winsorize, mã hóa, rời rạc hóa, log-transform "
    "và tạo các đặc trưng tương tác cho mô hình."
)

df = load_processed_df()
sp = load_scaler_params()
feature_imp = load_feature_importance()

if df.empty:
    st.error("Không tìm thấy `data/processed/crop_yield_processed.csv`.")
    st.stop()

tab_pre, tab_features, tab_figures = st.tabs([
    "🧹 Tiền xử lý",
    "🧬 Kỹ thuật Đặc trưng",
    "🖼️ Biểu đồ gốc Pipeline"
])

with tab_pre:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng sau xử lý", f"{len(df):,}")
    c2.metric("Số quốc gia", f"{df['Area'].nunique():,}")
    c3.metric("Số loại cây", f"{df['Item'].nunique():,}")
    c4.metric("Số năm", f"{df['Year'].nunique():,}")

    st.markdown("### 1. Kiểm tra và loại bỏ bản ghi bất thường")
    st.write("""
    Pipeline loại bỏ các bản ghi phi lý, sau đó kiểm tra missing value:
    năng suất không hợp lý, lượng mưa âm, thuốc trừ sâu âm và nhiệt độ ngoài
    miền hợp lý. Dataset chính được khóa trong khoảng quan sát 1990–2013.
    """)

    bounds = sp.get("bounds", {})
    check_df = pd.DataFrame({
        "Cột": ["hg/ha_yield", "average_rain_fall_mm_per_year", "pesticides_tonnes", "avg_temp"],
        "Giá trị nhỏ nhất": [
            df["hg/ha_yield"].min(),
            df["average_rain_fall_mm_per_year"].min(),
            df["pesticides_tonnes"].min(),
            df["avg_temp"].min()
        ],
        "Giá trị lớn nhất": [
            df["hg/ha_yield"].max(),
            df["average_rain_fall_mm_per_year"].max(),
            df["pesticides_tonnes"].max(),
            df["avg_temp"].max()
        ],
        "Số giá trị thiếu": [
            int(df["hg/ha_yield"].isna().sum()),
            int(df["average_rain_fall_mm_per_year"].isna().sum()),
            int(df["pesticides_tonnes"].isna().sum()),
            int(df["avg_temp"].isna().sum())
        ]
    })
    st.dataframe(check_df, use_container_width=True, hide_index=True)

    st.markdown("### 2. Winsorize Outlier (1% – 99%)")
    st.write("""
    Các biến liên tục được giới hạn ở hai phân vị ngoài cùng để giảm ảnh hưởng
    của outlier mà vẫn giữ được kích thước mẫu. Thuật toán được áp dụng nhất quán
    trước khi mã hóa và huấn luyện mô hình.
    """)

    if "log_yield" in df.columns:
        c_hist1, c_hist2 = st.columns(2)
        with c_hist1:
            fig_yield = px.histogram(
                df, x="hg/ha_yield", nbins=60,
                title="Phân bố Năng suất sau tiền xử lý"
            )
            fig_yield.update_layout(
                height=380, xaxis_title="Năng suất (hg/ha)",
                yaxis_title="Số mẫu"
            )
            st.plotly_chart(fig_yield, use_container_width=True)
        with c_hist2:
            fig_log = px.histogram(
                df, x="log_yield", nbins=60,
                title="Phân bố Log(Yield) sau log1p"
            )
            fig_log.update_layout(
                height=380, xaxis_title="log(1 + năng suất)",
                yaxis_title="Số mẫu"
            )
            st.plotly_chart(fig_log, use_container_width=True)

    st.markdown("### 3. Mã hóa & rời rạc hóa cho Apriori")
    st.write("""
    Các cột danh mục được mã hóa bằng Label Encoding. Để khai phá luật kết hợp,
    năng suất, lượng mưa, nhiệt độ và thuốc trừ sâu được rời rạc thành các
    nhóm Low/Medium/High hoặc Cold/Temperate/Hot/LowPest/ModeratePest/HighPest.
    """)

    cat_cols = [c for c in ["yield_cat", "rain_cat", "temp_cat", "pest_cat"] if c in df.columns]
    cat_tables = []
    for col in cat_cols:
        counts = df[col].value_counts(dropna=False).rename_axis("Nhóm").reset_index(name="Số mẫu")
        counts["Biến"] = col
        cat_tables.append(counts)
    if cat_tables:
        cat_df = pd.concat(cat_tables, ignore_index=True)
        fig_cat = px.bar(
            cat_df, x="Nhóm", y="Số mẫu", color="Nhóm",
            facet_col="Biến", facet_col_wrap=2,
            title="Phân bố các biến được rời rạc hóa"
        )
        fig_cat.update_layout(height=520, showlegend=False)
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown("### 4. Đặc trưng thời gian")
    time_cols = [c for c in ["year_norm", "decade", "log_pesticides", "log_rain"] if c in df.columns]
    if time_cols:
        st.dataframe(
            df[["Year"] + time_cols].drop_duplicates("Year").sort_values("Year").head(24),
            use_container_width=True,
            hide_index=True
        )

with tab_features:
    st.markdown("### Kỹ thuật đặc trưng")
    st.write("""
    Pipeline tạo khoảng 44 đặc trưng từ 7 biến nền, bao gồm log-transform,
    tương tác khí hậu, đặc trưng đa thức, thống kê theo loại cây/quốc gia,
    grow_score theo điều kiện tối ưu FAO và các chỉ báo stress.
    """)

    if sp:
        feature_names = sp.get("feature_names", [])
        c1, c2, c3 = st.columns(3)
        c1.metric("Tổng đặc trưng mô hình", len(feature_names))
        c2.metric("Mô hình đầu vào", "XGBoost")
        c3.metric("Chuẩn hóa", "Mean / Scale")

        st.markdown("#### Nhóm đặc trưng được tạo")
        feature_groups = pd.DataFrame([
            ("Biến gốc & mã hóa", "Year, Area_enc, Item_enc, lượng mưa, nhiệt độ, thuốc trừ sâu"),
            ("Log & chuẩn hóa thời gian", "log_pesticides, log_rain, year_norm, decade"),
            ("Tương tác", "rain_x_temp, pest_x_rain, pest_x_temp, rain_per_temp, temp_rain_ratio"),
            ("Đa thức", "rain_sq, temp_sq, pest_sq, rain_cb"),
            ("Thống kê theo cây/quốc gia", "aver_crop_mean/std, pest_crop_mean/std, yield_vs_crop_mean"),
            ("Sinh trưởng & thích nghi", "grow_score, rain/temp deviation from optimum"),
            ("Stress & thời gian", "heat/drought/flood/frost stress, stress_count, is_modern"),
            ("Nhóm cây năng suất cao", "is_high_yield_crop")
        ], columns=["Nhóm", "Ví dụ đặc trưng"])
        st.dataframe(feature_groups, use_container_width=True, hide_index=True)

        st.markdown("#### Danh sách 44 đặc trưng đầu vào")
        feature_table = pd.DataFrame({"STT": range(1, len(feature_names) + 1), "Tên đặc trưng": feature_names})
        st.dataframe(feature_table, use_container_width=True, hide_index=True, height=420)

    if sp.get("crop_opt"):
        st.markdown("#### Điều kiện mưa/nhiệt độ tối ưu theo loại cây")
        opt_rows = [
            {"Loại cây": crop, "Mưa tối ưu (mm/năm)": values["rain"], "Nhiệt độ tối ưu (°C)": values["temp"]}
            for crop, values in sp["crop_opt"].items()
        ]
        opt_df = pd.DataFrame(opt_rows).sort_values("Loại cây")
        st.dataframe(opt_df, use_container_width=True, hide_index=True)

    if feature_imp:
        st.markdown("#### Tương quan/tầm quan trọng của đặc trưng mới")
        fi_df = pd.DataFrame([
            {"Đặc trưng": name, "Tầm quan trọng": value}
            for name, value in feature_imp.items()
        ]).sort_values("Tầm quan trọng", ascending=False).head(20)
        fi_df["Tầm quan trọng (%)"] = fi_df["Tầm quan trọng"] * 100

        fig_imp = px.bar(
            fi_df.sort_values("Tầm quan trọng (%)"),
            x="Tầm quan trọng (%)", y="Đặc trưng",
            orientation="h", text="Tầm quan trọng (%)",
            title="Top 20 đặc trưng sau Feature Engineering"
        )
        fig_imp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_imp.update_layout(height=650, yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)

with tab_figures:
    st.markdown("### Biểu đồ gốc từ pipeline")
    fig_pairs = [
        ("03_preprocessing.png", "Tiền xử lý dữ liệu"),
        ("04_feature_engineering.png", "Kỹ thuật đặc trưng")
    ]
    for filename, caption in fig_pairs:
        path = FIGURES_DIR / filename
        if path.exists():
            st.markdown(f"#### {caption}")
            st.image(str(path), use_container_width=True)
