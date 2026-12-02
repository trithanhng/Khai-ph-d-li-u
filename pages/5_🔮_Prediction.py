import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from src.ui_helpers import (
    apply_custom_css, render_sidebar, predict_single,
    load_scaler_params, load_processed_df, load_meta
)

st.set_page_config(
    page_title="Dự Báo Năng Suất | Đề Tài 7",
    page_icon="🔮",
    layout="wide"
)

apply_custom_css()
render_sidebar()

st.title("🔮 Dự Báo Năng Suất Nông Nghiệp Tương Tác")
st.markdown("""
Hệ thống kết nối trực tiếp với mô hình **XGBoost Tuned** đã được huấn luyện và kiểm định tính nhất quán.
Người dùng có thể chọn kịch bản mẫu có sẵn hoặc tự do điều chỉnh các yếu tố khí hậu, mùa vụ để nhận kết quả dự báo.
""")

df_proc = load_processed_df()
sp = load_scaler_params()
meta = load_meta()

all_areas = sorted(df_proc["Area"].unique().tolist()) if not df_proc.empty else []
all_items = sorted(df_proc["Item"].unique().tolist()) if not df_proc.empty else []

# Preset Scenarios
st.markdown("### ⚡ Kịch Bản Thực Nghiệm Nhanh (Preset Scenarios)")
col_p1, col_p2, col_p3, col_p4 = st.columns(4)

preset_choice = None
with col_p1:
    if st.button("🥔 Khoai tây tại Ấn Độ (2013)", use_container_width=True):
        preset_choice = {"area": "India", "item": "Potatoes", "year": 2013, "rain": 1083.0, "pest": 42000.0, "temp": 24.5, "dev": 0.5}
with col_p2:
    if st.button("🌽 Ngô tại Brazil (2010)", use_container_width=True):
        preset_choice = {"area": "Brazil", "item": "Maize", "year": 2010, "rain": 1761.0, "pest": 300000.0, "temp": 25.0, "dev": 0.0}
with col_p3:
    if st.button("🌾 Lúa gạo tại Indonesia (2012)", use_container_width=True):
        preset_choice = {"area": "Indonesia", "item": "Rice, paddy", "year": 2012, "rain": 2700.0, "pest": 25000.0, "temp": 26.5, "dev": 0.2}
with col_p4:
    if st.button("🥖 Lúa mì tại Canada (2011)", use_container_width=True):
        preset_choice = {"area": "Canada", "item": "Wheat", "year": 2011, "rain": 537.0, "pest": 22000.0, "temp": 6.8, "dev": 0.0}

# Initialize session state for inputs
if "pred_area" not in st.session_state:
    st.session_state.pred_area = "India" if "India" in all_areas else all_areas[0]
if "pred_item" not in st.session_state:
    st.session_state.pred_item = "Potatoes" if "Potatoes" in all_items else all_items[0]
if "pred_year" not in st.session_state:
    st.session_state.pred_year = 2013
if "pred_rain" not in st.session_state:
    st.session_state.pred_rain = 1000.0
if "pred_pest" not in st.session_state:
    st.session_state.pred_pest = 35000.0
if "pred_temp" not in st.session_state:
    st.session_state.pred_temp = 22.0
if "pred_dev" not in st.session_state:
    st.session_state.pred_dev = 0.0

if preset_choice:
    st.session_state.pred_area = preset_choice["area"]
    st.session_state.pred_item = preset_choice["item"]
    st.session_state.pred_year = preset_choice["year"]
    st.session_state.pred_rain = preset_choice["rain"]
    st.session_state.pred_pest = preset_choice["pest"]
    st.session_state.pred_temp = preset_choice["temp"]
    st.session_state.pred_dev = preset_choice["dev"]
    st.rerun()

st.write("")

# -------------------------------------------------------------
# INPUT FORM
# -------------------------------------------------------------
st.markdown("### 📝 Biểu Mẫu Nhập Liệu Điều Kiện Canh Tác")

with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        area_idx = all_areas.index(st.session_state.pred_area) if st.session_state.pred_area in all_areas else 0
        input_area = st.selectbox("1. Quốc gia canh tác (Area):", options=all_areas, index=area_idx)

    with c2:
        item_idx = all_items.index(st.session_state.pred_item) if st.session_state.pred_item in all_items else 0
        input_item = st.selectbox("2. Loại cây trồng (Item):", options=all_items, index=item_idx)

    with c3:
        input_year = st.number_input("3. Năm dự báo (Year):", min_value=1990, max_value=2030, value=int(st.session_state.pred_year), step=1)

    c4, c5, c6 = st.columns(3)
    with c4:
        input_rain = st.number_input(
            "4. Lượng mưa trung bình năm (mm):",
            min_value=50.0, max_value=4000.0,
            value=float(st.session_state.pred_rain), step=50.0,
            help="Theo FAO: Lượng mưa canh tác phổ biến từ 400 đến 2,500 mm/năm."
        )

    with c5:
        input_pest = st.number_input(
            "5. Lượng thuốc trừ sâu sử dụng (tấn):",
            min_value=0.0, max_value=400000.0,
            value=float(st.session_state.pred_pest), step=1000.0,
            help="Tổng lượng hoạt chất thuốc bảo vệ thực vật sử dụng trong nông nghiệp quốc gia."
        )

    with c6:
        input_temp = st.number_input(
            "6. Nhiệt độ trung bình năm (°C):",
            min_value=-5.0, max_value=45.0,
            value=float(st.session_state.pred_temp), step=0.5,
            help="Nhiệt độ trung bình không khí tại vùng canh tác."
        )

    # Advanced adjustment for harvest condition
    with st.expander("⚙️ **Cài đặt nâng cao: Giả định chất lượng mùa vụ**", expanded=False):
        dev_option = st.select_slider(
            "Mức độ thuận lợi thời tiết & chăm sóc:",
            options=[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            value=float(st.session_state.pred_dev),
            format_func=lambda x: {
                -1.5: "Rất kém / Dịch bệnh nặng (-1.5σ)",
                -1.0: "Kém thuận lợi (-1.0σ)",
                -0.5: "Dưới trung bình (-0.5σ)",
                0.0: "Bình thường / Điển hình (0.0σ)",
                0.5: "Khá thuận lợi (+0.5σ)",
                1.0: "Thuận lợi / Được mùa (+1.0σ)",
                1.5: "Rất bội thu (+1.5σ)"
            }[x]
        )

    submitted = st.form_submit_button("🔮 **TIẾN HÀNH DỰ BÁO NĂNG SUẤT**", use_container_width=True)

# -------------------------------------------------------------
# PREDICTION RESULTS DISPLAY
# -------------------------------------------------------------
if submitted or preset_choice or "has_predicted" in st.session_state:
    st.session_state.has_predicted = True

    # Run prediction
    res = predict_single(
        area=input_area,
        item=input_item,
        year=input_year,
        rain=input_rain,
        pest=input_pest,
        temp=input_temp,
        yield_dev=dev_option
    )

    if res:
        st.markdown("---")
        st.markdown(f"## 🎯 Kết Quả Dự Báo: **{input_item}** tại **{input_area}** (Năm {input_year})")

        # Row 1: Big KPI Results
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #2e7d32;">
                <h4>Năng Suất Dự Báo</h4>
                <div class="val">{res['yield_hg_ha']:,.0f}</div>
                <div class="sub">hg/ha (hektogram / hecta)</div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #1976d2;">
                <h4>Quy Đổi Đơn Vị Tạ</h4>
                <div class="val">{res['yield_ta_ha']:,.1f}</div>
                <div class="sub">Tạ / hecta</div>
            </div>
            """, unsafe_allow_html=True)

        with r3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #7b1fa2;">
                <h4>Quy Đổi Đơn Vị Tấn</h4>
                <div class="val">{res['yield_tan_ha']:,.2f}</div>
                <div class="sub">Tấn / hecta</div>
            </div>
            """, unsafe_allow_html=True)

        with r4:
            diff_color = "#2e7d32" if res["diff_pct"] >= 0 else "#c62828"
            diff_sign = "+" if res["diff_pct"] >= 0 else ""
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: {diff_color};">
                <h4>So Với Trung Bình Giống</h4>
                <div class="val" style="color: {diff_color};">{diff_sign}{res['diff_pct']:.1f}%</div>
                <div class="sub">TB: {res['crop_mean_yield']:,.0f} hg/ha</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        # Row 2: Charts and Agricultural Analysis
        res_col1, res_col2 = st.columns([1.1, 0.9])

        with res_col1:
            st.markdown("### 📊 Đánh Giá Mức Năng Suất So Với Thang Đo Lịch Sử")
            gauge_fig = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=res["yield_hg_ha"],
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": f"Năng suất {input_item} (hg/ha)", "font": {"size": 18}},
                delta={"reference": res["crop_mean_yield"], "increasing": {"color": "green"}, "decreasing": {"color": "red"}},
                gauge={
                    "axis": {"range": [0, max(res["yield_hg_ha"] * 1.3, res["crop_mean_yield"] * 1.5)]},
                    "bar": {"color": "#2e7d32"},
                    "steps": [
                        {"range": [0, res["crop_mean_yield"] * 0.7], "color": "#ffebee"},
                        {"range": [res["crop_mean_yield"] * 0.7, res["crop_mean_yield"] * 1.15], "color": "#fff9c4"},
                        {"range": [res["crop_mean_yield"] * 1.15, max(res["yield_hg_ha"] * 1.3, res["crop_mean_yield"] * 1.5)], "color": "#e8f5e9"}
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": res["yield_hg_ha"]
                    }
                }
            ))
            gauge_fig.update_layout(height=350, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(gauge_fig, use_container_width=True)

        with res_col2:
            st.markdown("### 🌾 Đánh Giá Thích Nghi Khí Hậu (FAO Standards)")
            st.markdown(f"""
            - **Điểm sinh trưởng tối ưu (grow_score):** `{res['grow_score']:.3f}` / 1.000
            - **Lượng mưa tối ưu (FAO):** `{res['opt_rain']} mm` (Lệch: `{res['d_rain']:.0f} mm`)
            - **Nhiệt độ tối ưu (FAO):** `{res['opt_temp']} °C` (Lệch: `{res['d_temp']:.1f} °C`)
            """)

            # Agro-stress checks
            st.markdown("#### ⚠️ Cảnh Báo Nguy Cơ Nông Nghiệp:")
            stresses = res["stresses"]
            if stresses["stress_count"] == 0:
                st.success("✅ **Điều kiện thời tiết an toàn:** Không phát hiện nguy cơ nhiệt độ hoặc lượng mưa cực đoan.")
            else:
                if stresses["heat_stress"]:
                    st.warning("🔥 **Nguy cơ stress nhiệt:** Nhiệt độ vượt quá 32°C có thể gây cháy lá, giảm tỷ lệ thụ phấn.")
                if stresses["drought_stress"]:
                    st.error("🏜️ **Nguy cơ hạn hán nghiêm trọng:** Lượng mưa dưới 250 mm/năm đòi hỏi hệ thống tưới tiêu chủ động.")
                if stresses["flood_risk"]:
                    st.warning("🌊 **Nguy cơ ngập úng:** Lượng mưa trên 2,500 mm/năm cần chú ý hệ thống thoát nước.")
                if stresses["frost_risk"]:
                    st.error("❄️ **Nguy cơ sương giá / rét đậm:** Nhiệt độ dưới 5°C ảnh hưởng tiêu cực tới quá trình sinh trưởng.")

        # Row 3: Feature vector breakdown
        with st.expander("🔍 **Xem chi tiết 44 đặc trưng đầu vào gửi đến mô hình XGBoost**"):
            feat_df = pd.DataFrame(list(res["raw_features"].items()), columns=["Tên Đặc Trưng", "Giá Trị"])
            st.dataframe(feat_df, use_container_width=True)
    else:
        st.error("Không thể tải mô hình dự báo. Vui lòng kiểm tra file `outputs/models/xgb_best_model.pkl`.")
