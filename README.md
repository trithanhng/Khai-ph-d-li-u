# TRƯỜNG ĐẠI HỌC BÁCH KHOA

## KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH

# BÁO CÁO BÀI TẬP LỚN

**Học phần:** Khai phá dữ liệu CO3029  
**Đề tài:** Dự báo Năng suất cây trồng  
**Giảng viên hướng dẫn:** TS. Bùi Tiến Đức  

**Họ và tên:** Nguyễn Trí Thành  
**MSSV:** 2313127  
**Lớp:** L01

**Dataset:** Kaggle Crop Yield Prediction Dataset (FAO + World Bank)  
**Mô hình tốt nhất:** XGBoost Regressor (Hyperparameter Tuned)
**Hiệu năng trên giao diện:** R² = 0.9989 · MAE = 1,488 hg/ha · MAPE = 1.93%

---

## Dữ liệu đầu vào (5 file Kaggle)

Đặt tất cả file vào thư mục `data/raw/`:

| File              | Mô tả                                         | Kích thước   | Nguồn      |
| ----------------- | --------------------------------------------- | ------------ | ---------- |
| `yield_df.csv`    | Dataset đã ghép sẵn **(dùng trực tiếp)**      | ~28,200 dòng | Kaggle     |
| `yield.csv`       | Năng suất cây trồng theo quốc gia/năm từ 1961 | ~56,700 dòng | FAO        |
| `pesticides.csv`  | Lượng thuốc trừ sâu sử dụng (1990–2016)       | ~4,350 dòng  | FAO        |
| `rainfall.csv`    | Lượng mưa trung bình năm (1985–2017)          | ~6,730 dòng  | World Bank |
| `temperature.csv` | Nhiệt độ trung bình năm (1743–2013)           | ~71,300 dòng | FAOSTAT    |

### Cấu trúc `yield_df.csv` (dataset chính)

| Cột                             | Mô tả                         | Đơn vị |
| ------------------------------- | ----------------------------- | ------ |
| `Area`                          | Quốc gia (101 quốc gia)       | —      |
| `Item`                          | Loại cây trồng (10 loại)      | —      |
| `Year`                          | Năm (1990–2013)               | —      |
| `hg/ha_yield`                   | Năng suất **(biến mục tiêu)** | hg/ha  |
| `average_rain_fall_mm_per_year` | Lượng mưa TB năm              | mm/yr  |
| `pesticides_tonnes`             | Lượng thuốc trừ sâu           | tấn    |
| `avg_temp`                      | Nhiệt độ trung bình           | °C     |

---

## Cấu trúc thư mục

```
BTL/
├── data/
│   ├── raw/                         ← 5 file data kanggle
│   └── processed/                   ← Sinh ra khi chạy pipeline
├── src/
│   ├── data/loader.py
│   ├── features/engineering.py
│   ├── mining/miner.py
│   ├── models/trainer.py
│   ├── evaluation/evaluator.py
│   └── ui_helpers.py
├── app.py                          ← Trang chủ Streamlit
├── pages/
│   ├── 1_📊_EDA.py
│   ├── 2_⛏️_Data_Mining.py
│   ├── 3_⚙️_Preprocessing_FeatureEngineering.py
│   ├── 4_📈_Model_Evaluation.py
│   └── 5_🔮_Prediction.py
├── scripts/
│   └── run_pipeline.py
├── outputs/
│   ├── models/                      ← Model đã train (.pkl)
│   └── reports/                     ← Báo cáo JSON
├── requirements.txt
└── README.md
```

---

## Cài đặt & Chạy

```bash
# 1. Tạo môi trường
python -m venv dataminingbtl
dataminingbtl\Scripts\activate

# 2. Cài thư viện
pip install -r requirements.txt

# 3. Chạy toàn bộ pipeline tự động
python scripts/run_pipeline.py --step all

# 4. Chạy từng bước (tùy chọn)
python scripts/run_pipeline.py --step 01   # Chuẩn bị dữ liệu
python scripts/run_pipeline.py --step 02   # EDA
python scripts/run_pipeline.py --step 03   # Preprocessing
python scripts/run_pipeline.py --step 04   # Feature Engineering
python scripts/run_pipeline.py --step 05   # Mining (Apriori + K-Means)
python scripts/run_pipeline.py --step 06   # Modeling & Evaluation

# 5. Khởi động Web UI bằng Streamlit
streamlit run app.py

```

Sau khi Streamlit khởi động, trình duyệt thường tự mở tại địa chỉ `http://localhost:8501`.
Để chạy lại Web UI sau khi sửa code, lưu file và Streamlit sẽ yêu cầu hoặc tự thực hiện hot reload.

### Giao diện Web UI bằng Streamlit

Ứng dụng được xây dựng với Streamlit để cung cấp dashboard trực quan, các tab phân tích và
biểu mẫu dự báo tương tác. Giao diện gồm trang chủ và 5 trang trong thư mục `pages/`;
Streamlit tự tạo menu điều hướng tương ứng ở thanh bên trái.

| Trang | Nội dung chính |
| --- | --- |
| `app.py` — Trang chủ | KPI tổng quan, mục tiêu, kiến trúc pipeline, tóm tắt kết quả và hướng dẫn điều hướng |
| `1_📊_EDA.py` | Phân phối dữ liệu, xu hướng thời gian, loại cây/quốc gia, tương quan và biểu đồ EDA |
| `2_⛏️_Data_Mining.py` | Khám phá luật kết hợp Apriori và kết quả phân cụm K-Means |
| `3_⚙️_Preprocessing_FeatureEngineering.py` | Tiền xử lý, Winsorize, mã hóa/rời rạc hóa, log-transform, 44 đặc trưng và grow_score |
| `4_📈_Model_Evaluation.py` | So sánh mô hình, hiệu năng mô hình tốt nhất, residual và tầm quan trọng đặc trưng |
| `5_🔮_Prediction.py` | Nhập điều kiện canh tác, chọn kịch bản mẫu và nhận kết quả dự báo theo từng đơn vị |

Các nhóm điều khiển và đầu ra trong giao diện bao gồm:

- **Thanh điều hướng:** sidebar chung hiển thị thông tin đề tài, trạng thái mô hình và chỉ số R²/MAE.
- **Dashboard:** các thẻ KPI, bảng dữ liệu, tab phân tích và biểu đồ Plotly tương tác.
- **Khu vực input:** các ô lựa chọn quốc gia/cây trồng, số năm, lượng mưa, thuốc trừ sâu,
  nhiệt độ và mức độ thuận lợi mùa vụ.
- **Kịch bản sẵn:** nút điền nhanh dữ liệu cho Potatoes—India, Maize—Brazil,
  Rice—Indonesia hoặc Wheat—Canada để người dùng thử nghiệm nhanh.
- **Kết quả dự báo:** hiển thị năng suất theo hg/ha, tạ/ha và tấn/ha, phần trăm so với trung bình
  loại cây, đồng hồ biểu diễn mức năng suất và phân tích điều kiện canh tác.

Thứ tự sử dụng được đề xuất:

1. Mở **Trang chủ** để xem tổng quan đề tài và pipeline.
2. Dùng **EDA**, **Data Mining**, **Model Evaluation** để xem kết quả phân tích.
3. Mở **Prediction** để nhập điều kiện canh tác hoặc chọn kịch bản có sẵn.
4. Nhấn nút dự báo để xem kết quả và nội dung phân tích.

---

## Hình ảnh Demo Ứng dụng

### 1. Trang chủ

![Trang chủ Crop Yield](./demo/00.png)

- Tổng dữ liệu: **28,242 dòng**
- Phạm vi: **101 quốc gia**, **10 loại cây trồng**, giai đoạn 1990–2013
- Mô hình tốt nhất: **XGBoost (Tuned)**
- KPI hiển thị: R² = **0.9989**, MAPE = **1.93%**
- Trang chủ còn trình bày mục tiêu bài toán, pipeline và tóm tắt 5 mô-đun phân tích/dự báo.

### 2. Phân tích Khám phá Dữ liệu (EDA)

![Trang EDA](./demo/01.png)

- Bộ lọc hỗ trợ chọn nhiều loại cây trồng, quốc gia và khoảng năm.
- Bộ dữ liệu sau lọc trong hình: **5,524 dòng**
- KPI nhanh: năng suất trung bình khoảng **108,575 hg/ha**, lượng mưa trung bình khoảng **1,203 mm/năm**, nhiệt độ trung bình **20.0°C**, thuốc trừ sâu trung bình khoảng **11,887 tấn/năm**.
- Cung cấp phân bố năng suất, xu hướng thời gian, phân tích theo loại cây/quốc gia và tương quan giữa các biến.

### 3. Khai phá dữ liệu bằng Apriori và K-Means

![Trang Data Mining](./demo/02.png)

- **87** luật kết hợp được rút trích ở thiết lập hiện tại.
- Có **11** luật dẫn đến `yield_High`, **8** luật dẫn đến `yield_Low`.
- Lift cao nhất đạt khoảng **3.87**; hình minh họa 48 luật phù hợp tiêu chí lọc.
- Giao diện gồm hai tab: luật kết hợp Apriori và phân cụm K-Means.
- Trọng tâm là tìm tổ hợp điều kiện cây trồng, lượng mưa, nhiệt độ và thuốc trừ sâu liên quan đến năng suất cao/thấp.

### 4. Tiền xử lý dữ liệu và kỹ thuật đặc trưng

![Trang Preprocessing và Feature Engineering](./demo/03.png)

- Hiển thị **13,130 dòng sau xử lý**, **101 quốc gia**, **10 loại cây** và **23 năm** dữ liệu.
- Thực hiện kiểm tra dữ liệu thiếu, Winsorize, mã hóa/rời rạc hóa, log-transform và tạo đặc trưng.
- Các đặc trưng quan trọng gồm `grow_score`, thống kê theo loại cây/quốc gia, tương tác khí hậu và các cờ điều kiện stress.
- Giao diện minh họa pipeline tiền xử lý trước khi đưa dữ liệu vào mô hình học máy.

### 5. Đánh giá mô hình học máy

![Trang Model Evaluation](./demo/04.png)

- XGBoost (Tuned) là mô hình chiến thắng.
- Kết quả hiển thị: R² test = **0.9989**, R² 5-Fold Cross-Validation = **0.9967 ± 0.0021**, MAPE = **1.93%**, MAE = **1,488 hg/ha**.
- Bảng xếp hạng trực quan cho phép so sánh 6 mô hình theo R², MAE, RMSE và MAPE.
- Các tab bổ sung trình bày chi tiết XGBoost, dải sai số, đánh giá theo loại cây, feature importance và xu hướng năng suất.

### 6. Dự báo năng suất

![Trang Prediction](./demo/05.png)

- Ví dụ dự báo: **Potatoes tại India, năm 2013**.
- Năng suất dự báo: **179,692 hg/ha**.
- Quy đổi: **179.7 tạ/ha** và **17.97 tấn/ha**.
- Mức dự báo thấp hơn trung bình của loại cây khoảng **0.3%**.
- Giao diện đánh giá `grow_score`, lượng mưa tối ưu theo FAO, nhiệt độ tối ưu và cảnh báo điều kiện canh tác.
- Hệ thống hỗ trợ nhập liệu tùy chỉnh hoặc điền nhanh các kịch bản Potatoes–India, Maize–Brazil, Rice–Indonesia và Wheat–Canada.

---

## Luồng Pipeline

```
5 File CSV (Kaggle)
    │
    ▼
01. Data Preparation ─── Đọc 5 file, merge, làm sạch ban đầu
    │
    ▼
02. EDA ──────────────── Phân phối, xu hướng, tương quan, quốc gia
    │
    ▼
03. Preprocessing ─────── Winsorize, log-transform, rời rạc hóa
    │
    ▼
04. Feature Engineering ── 20+ đặc trưng: grow_score, crop stats, interaction
    │
    ▼
05. Mining ────────────── Apriori (luật kết hợp) + K-Means K=9 (phân cụm)
    │
    ▼
06. Modeling & Eval ────── 6 mô hình hồi quy, XGBoost tốt nhất, time-series
```

---

## Kết quả & Phân tích

---

### Bước 01 — Tổng quan 5 File Dữ liệu Kaggle

**Phân tích:**

| Biểu đồ                        | Quan sát                                                                          | Insight                                                                                   |
| ------------------------------ | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- |
| **Phân phối Năng suất**        | Lệch phải rất mạnh, phần lớn dưới 100k hg/ha, có outlier lên tới ~500k            | Cần log-transform trước khi mô hình hóa để tránh ảnh hưởng của outlier                    |
| **Năng suất TB theo Loại Cây** | Potatoes (~200k) vượt trội; Soybeans, Sorghum thấp nhất (<15k)                    | Chênh lệch năng suất giữa các loại cây lên tới **13 lần** — biến `Item` cực kỳ quan trọng |
| **Xu hướng 1990–2013**         | Tăng liên tục từ ~65k lên ~90k hg/ha                                              | Tiến bộ nông nghiệp toàn cầu ổn định — `Year` có giá trị dự báo tốt                       |
| **Thuốc trừ sâu TB/năm**       | Tăng đều từ ~15k lên ~25k tấn/nghìn, đặc biệt tăng nhanh sau 2005                 | Thâm canh nông nghiệp ngày càng tăng song song với năng suất                              |
| **Lượng mưa 5 quốc gia**       | Brazil và Vietnam có lượng mưa cao nhất (~1800 mm); Australia thấp nhất (~600 mm) | Lượng mưa dao động lớn giữa các quốc gia — cần chuẩn hóa theo vùng                        |
| **Nhiệt độ TB thế giới**       | Dao động 17.5–18.7°C, có xu hướng tăng nhẹ theo thời gian                         | Biến đổi khí hậu rõ ràng — nhiệt độ tăng có thể ảnh hưởng đến năng suất dài hạn           |

---

### Bước 02 — Phân tích Khám phá Dữ liệu (EDA)

#### 2.1 Phân phối Năng suất

**Phân tích:**

| Biểu đồ                    | Quan sát                                                                          | Insight                                                        |
| -------------------------- | --------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| **Phân phối gốc (skewed)** | Lệch phải mạnh, đuôi dài tới ~500k hg/ha; phần lớn tập trung <50k                 | Không thể đưa thẳng vào mô hình tuyến tính — cần biến đổi      |
| **Log-transform**          | Sau log1p, phân phối gần chuẩn, đỉnh tại ~10 (~22k hg/ha)                         | Log-transform thành công: phân phối đối xứng hơn rõ rệt        |
| **Box plot theo Loại Cây** | Cassava và Potatoes có median cao nhất và IQR rộng nhất; Soybeans/Sorghum IQR hẹp | Cây có củ biến động lớn hơn ngũ cốc — khó dự báo chính xác hơn |

#### 2.2 Năng suất theo Loại Cây và Quốc gia

**Phân tích:**

| Biểu đồ                        | Quan sát                                                                          | Insight                                                                        |
| ------------------------------ | --------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| **Năng suất TB theo Loại Cây** | Potatoes (~200k) > Cassava (~150k) > Sweet potatoes/Yams (~120k) > ngũ cốc (<50k) | Phân hóa rõ ràng giữa cây có củ và ngũ cốc — `Item` là feature quan trọng nhất |
| **Số mẫu theo Loại Cây**       | Maize và Potatoes có nhiều mẫu nhất (~4000); Plantains ít nhất (~500)             | Dataset không cân bằng về số mẫu — cần chú ý khi đánh giá theo loại cây        |

**Phân tích:**

| Biểu đồ                       | Quan sát                                                                                         | Insight                                                                               |
| ----------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------- |
| **Top 15 Quốc gia Cao nhất**  | UK, Belgium, Denmark dẫn đầu (~220–240k hg/ha); các nước Bắc Âu và châu Đại Dương chiếm phần lớn | Các nước phát triển với nông nghiệp thâm canh cao vượt trội rõ rệt                    |
| **Top 10 Quốc gia Thấp nhất** | Nepal, Angola, Ecuador (~33–35k hg/ha); đa số là nước đang phát triển châu Phi/Nam Mỹ            | Điều kiện khí hậu + trình độ kỹ thuật tạo ra khoảng cách năng suất lên tới **30 lần** |

#### 2.3 Xu hướng Thời gian

**Phân tích:**

| Biểu đồ                       | Quan sát                                                                                 | Insight                                                                            |
| ----------------------------- | ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| **Năng suất TB toàn cầu**     | Tăng từ ~65k (1990) lên ~90k hg/ha (2013), slope +1.10k/yr                               | Xu hướng tăng rất tuyến tính — `Year` và các feature dạng thời gian có giá trị cao |
| **Top 6 Loại Cây — xu hướng** | Potatoes (~175→235k), Cassava tăng mạnh nhất; Rice, paddy tăng chậm nhất                 | Cassava và Potatoes hưởng lợi nhiều nhất từ tiến bộ kỹ thuật                       |
| **Tốc độ tăng theo Loại Cây** | Cassava (~3000 hg/ha/năm) và Potatoes (~2900) dẫn đầu; Soybeans/Plantains tăng chậm nhất | Đầu tư R&D nông nghiệp tập trung chủ yếu vào cây có củ                             |
| **Số mẫu theo Năm**           | ~1200 mẫu/năm, phân bổ đồng đều từ 1990–2013                                             | Dataset không bị thiếu năm — train/test split theo thời gian hoàn toàn hợp lệ      |

#### 2.4 Tương quan và Lượng mưa vs Năng suất

**Phân tích:**

| Biểu đồ                        | Quan sát                                                                                    | Insight                                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| **Ma trận Tương quan Pearson** | Temp–Rain tương quan 0.31; Yield với tất cả biến gốc chỉ đạt 0.00–0.09                      | Các biến gốc hầu như không tương quan thẳng với Yield → **bắt buộc phải có feature engineering** |
| **Lượng mưa vs Năng suất**     | Phân tán rất rộng ở mọi mức lượng mưa; Potatoes (cam) và Cassava (đỏ) nổi bật với yield cao | Lượng mưa đơn lẻ không giải thích được yield — loại cây mới là yếu tố quyết định                 |

---

### Bước 03 — Tiền xử lý Dữ liệu

**Phân tích:**

| Biểu đồ                 | Quan sát                                                                     | Insight                                                                |
| ----------------------- | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| **Yield: Trước vs Sau** | Sau xử lý, loại bỏ outlier ngoài 500k; phân phối gọn hơn nhưng giữ hình dạng | Winsorize hiệu quả: loại nhiễu mà không làm mất dữ liệu                |
| **Phân bố yield_cat**   | Low/Medium/High phân bổ gần bằng nhau: 33%–34%–33%                           | Dataset cân bằng tốt — thuận lợi cho Apriori và phân tích phân lớp     |
| **Log-transform Yield** | Phân phối gần chuẩn sau log1p, đỉnh tại ~10                                  | Xác nhận log-transform phù hợp làm target variable cho mô hình hồi quy |
| **Phân bố rain_cat**    | Moderate (vàng) > Dry > Wet — phân bổ khá đều                                | Ba nhóm lượng mưa cân bằng, phù hợp làm item trong Apriori             |
| **Phân bố temp_cat**    | Temperate/Cold/Hot gần đều nhau (~9500–10000 mẫu mỗi nhóm)                   | Phân phối nhiệt độ đều → không bị bias nhóm trong luật kết hợp         |
| **Số mẫu theo Năm**     | ~1200 mẫu/năm, đồng đều 1990–2013                                            | Không có năm nào bị mất dữ liệu — chuỗi thời gian hoàn chỉnh           |

---

### Bước 04 — Kỹ thuật Đặc trưng (Feature Engineering)

**Phân tích:**

| Biểu đồ                                        | Quan sát                                                                                                                         | Insight                                                                                                                   |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| **Top 20 đặc trưng tương quan với log(yield)** | `is_high_yield_crop` (r≈0.78) và `yield_vs_crop_mean` (r≈0.50) dẫn đầu xa; các biến gốc như `Year`, `avg_temp` chỉ đạt 0.09–0.10 | Feature engineering tăng tương quan **~8 lần** so với biến gốc — bước then chốt của pipeline                              |
| **Grow Score vs Yield**                        | Điểm màu theo loại cây; tương quan dương rõ ràng — grow_score cao thì yield cao                                                  | `grow_score` nắm bắt điều kiện khí hậu tổng hợp nhưng sự phân tán theo màu cho thấy loại cây vẫn là yếu tố chi phối chính |

**Top features được tạo ra:**

- `is_high_yield_crop`: Flag nhị phân — Potatoes/Cassava/Sweet potatoes/Yams = 1 (tương quan r=0.78)
- `yield_vs_crop_mean`: Năng suất so với trung bình lịch sử của loại cây (r=0.50)
- `aver_crop_mean`, `avg__crop_std`: Thống kê lịch sử trung bình và độ lệch chuẩn theo crop
- `pest_x_rain`, `rain_x_temp`: Tương tác giữa các biến khí hậu
- `temp_rain_ratio`: Tỉ lệ nhiệt độ/lượng mưa

---

### Bước 05 — Khai phá Dữ liệu: Apriori + K-Means

**Phân tích:**

| Biểu đồ                                      | Quan sát                                                                                 | Insight                                                                    |
| -------------------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **High-Yield Rules (support vs confidence)** | Nhiều luật có confidence 0.90–1.00, support 0.04–0.14                                    | Luật có độ tin cậy rất cao — điều kiện dẫn đến High Yield khá xác định     |
| **Top Luật → High Yield (by Lift)**          | `crop_Cassava` và các biến thể Potatoes+điều kiện khí hậu có lift 2.3–3.0                | Lift > 2.3 cho thấy mối liên hệ mạnh — không phải ngẫu nhiên               |
| **Elbow + Silhouette**                       | Silhouette đạt cao nhất tại **K=9**; Silhouette Score = **0.3158**; Inertia giảm dần     | **K=9 là số cụm tối ưu** theo tiêu chí Silhouette trong phạm vi khảo sát     |
| **Clusters: Rain vs Yield**                  | 9 cụm phân tách theo lượng mưa và mức năng suất                                     | Các cụm mô tả rõ vùng khô, ôn hòa, nóng ẩm và vùng thâm canh                |
| **Clusters: Temp vs Yield**                  | Cụm năng suất cao tập trung ở các vùng khí hậu khác nhau                              | Loại cây và điều kiện cục bộ vẫn là yếu tố quan trọng cùng với nhiệt độ     |
| **Phân phối Yield theo Cluster**             | Các cụm có quy mô và phân phối yield khác nhau                                       | K=9 tạo 9 hồ sơ nông nghiệp chi tiết hơn thay vì gom quá rộng               |

**Luật kết hợp nổi bật:**

- `{crop_Cassava}` → `{yield_High}` — confidence ~1.00, lift ~3.0
- `{pest_LowPest, crop_Potatoes}` → `{yield_High}` — confidence ~0.95
- `{rain_Moderate, crop_Potatoes}` → `{yield_High}` — confidence ~0.92
- `{temp_Cold, crop_Potatoes}` → `{yield_High}` — confidence ~0.88

---

### Bước 06 — Mô hình hóa & Đánh giá

**Phân tích:**

| Biểu đồ                           | Quan sát                                                                                                                 | Insight                                                                                          |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| **R² Score — 6 mô hình**          | XGBoost (Tuned) R²≈0.9989; các mô hình ensemble vượt trội hơn các mô hình tuyến tính                                | XGBoost nắm bắt phi tuyến tốt và đạt độ phù hợp rất cao trên tập kiểm tra                        |
| **MAE — 6 mô hình**               | XGBoost MAE≈1,488 hg/ha; các mô hình tuyến tính có sai số cao hơn đáng kể                                             | XGBoost giảm sai số tuyệt đối rõ rệt so với mô hình tuyến tính                                  |
| **Actual vs Predicted (XGBoost)** | Điểm bám rất sát đường y=x lên tới 400k hg/ha; phân tán nhỏ                                                              | Mô hình generalize xuất sắc — không chỉ tốt ở yield thấp mà cả yield rất cao                     |
| **Top 20 Feature Importances**    | `is_high_yield_crop` (0.75) và `pest_crop_std` (0.08) quan trọng nhất; các biến gốc như `avg_temp`, `rainfall` đứng cuối | Feature `is_high_yield_crop` một mình chiếm ~75% contribution — xác nhận loại cây là yếu tố số 1 |
| **Residuals Distribution**        | Phân phối residual cực kỳ hẹp, tập trung sát 0; đuôi phải nhỏ                                                            | Mô hình hầu như không có bias hệ thống — sai số rất nhỏ và đồng đều                              |
| **Mean Residual theo Loại Cây**   | Residual phân bố không đều theo từng loại cây; phần lớn tập trung quanh mức gần 0                                    | Sai số cần được xem cùng feature importance và độ đo theo từng loại cây                          |
| **Xu hướng Năng suất Tổng thể**   | Slope +1081 hg/ha/năm — tăng rất nhanh và tuyến tính từ ~65k lên ~90k                                                    | Xu hướng mạnh hơn so với EDA ban đầu sau khi tổng hợp đủ dữ liệu                                 |
| **Xu hướng theo Loại Cây**        | Potatoes tăng từ ~175k lên ~235k; Rice, paddy ổn định quanh ~40k                                                         | Đầu tư kỹ thuật không đồng đều — cây có củ được cải thiện nhanh hơn nhiều                        |
| **R² theo Loại Cây**              | Hiệu năng duy trì ở mức rất cao cho hầu hết loại cây trên giao diện đánh giá                                           | Các loại cây có độ biến động lớn cần phân tích residual và sai số chuyên biệt                    |

---

## Tổng kết Kết quả

### So sánh 6 mô hình (Test set: 2009–2013)

| Mô hình                   | R²        | MAE (hg/ha)      |
| ------------------------- | --------- | ---------------- |
| **XGBoost (Tuned)**       | **0.9989** | **1,488**        |
| Random Forest (200 trees) | Cao        | Thấp hơn mô hình tuyến tính |
| Gradient Boosting         | Cao        | Thấp hơn mô hình tuyến tính |
| Linear Regression         | Thấp hơn ensemble | Cao hơn ensemble |
| Ridge (α=10)              | Thấp hơn ensemble | Cao hơn ensemble |
| Lasso (α=0.01)            | Thấp hơn ensemble | Cao hơn ensemble |

### Khai phá dữ liệu

| Kỹ thuật        | Kết quả                                              |
| --------------- | ---------------------------------------------------- |
| **K-Means**     | K=9 cụm tối ưu (Silhouette = 0.3158)                 |
| **Apriori**     | Luật High-Yield confidence cao nhất ~100%, lift ~3.0 |
| **Time-series** | Xu hướng tăng +1,081 hg/ha/năm (1990–2013)           |

---

## Insights Chính

1. **Loại cây là yếu tố quyết định nhất** — `is_high_yield_crop` chiếm ~75% feature importance; Potatoes/Cassava năng suất gấp 10–13 lần Sorghum/Soybeans
2. **Feature engineering là bước then chốt** — tăng tương quan với yield từ 0.09 (biến gốc) lên 0.78 (feature mới)
3. **Điều kiện High Yield:** Cây có củ (Potatoes/Cassava) + nhiệt độ ôn hòa 15–25°C + lượng mưa vừa phải 500–1500 mm/yr
4. **XGBoost vượt trội toàn diện** — R²≈0.9989, MAE≈1,488 hg/ha, MAPE≈1.93%
5. **Xu hướng tăng bền vững:** +1,081 hg/ha/năm — phản ánh tiến bộ kỹ thuật nông nghiệp mạnh mẽ, đặc biệt ở cây có củ

---
