# TRƯỜNG ĐẠI HỌC BÁCH KHOA

## KHOA KHOA HỌC VÀ KỸ THUẬT MÁY TÍNH

# BÁO CÁO BÀI TẬP LỚN

**Học phần:** Khai phá dữ liệu CO3029

<div align="center">

## **Đề tài: Dự báo Năng suất cây trồng**

**Giảng viên hướng dẫn:** TS. Bùi Tiến Đức  

**Họ và tên:** Nguyễn Trí Thành  
**MSSV:** 2313127  
**Lớp:** L02

**Tập dữ liệu:** Kaggle Crop Yield Prediction Dataset (FAO, World Bank, FAOSTAT)  
**Mô hình chủ lực:** XGBoost Regressor (Hyperparameter Tuned)  
**Năm học:** 2025 – 2026

</div>

---

## TÓM TẮT (ABSTRACT)

Trong bối cảnh biến đổi khí hậu và nhu cầu đảm bảo an ninh lương thực toàn cầu ngày càng cấp thiết, việc phân tích các yếu tố ảnh hưởng đến sản lượng nông nghiệp và xây dựng hệ thống dự báo năng suất cây trồng chính xác đóng vai trò quan trọng trong hoạch định chính sách và canh tác bền vững. Đề tài **"Dự báo Năng suất Cây trồng (Crop Yield Prediction)"** thực hiện quy trình Khai phá Dữ liệu (Data Mining) khép kín trên tập dữ liệu đa nguồn từ FAO, World Bank và FAOSTAT (giai đoạn 1990–2013), bao gồm **28,242 quan sát** tại **101 quốc gia** đối với **10 loại cây trồng** chủ lực.

Quy trình nghiên cứu được tổ chức thành hệ thống pipeline hoàn chỉnh gồm 6 giai đoạn kỹ thuật kết hợp giao diện Web tương tác: (1) Chuẩn bị và tích hợp 5 bảng dữ liệu gốc; (2) Phân tích khám phá dữ liệu (EDA) làm rõ phân phối lệch phải và xu hướng tăng trưởng theo thời gian; (3) Tiền xử lý dữ liệu bằng kỹ thuật Winsorization, biến đổi logarit (`log1p`) và rời rạc hóa biến; (4) Kỹ thuật đặc trưng (Feature Engineering) tạo **44 đặc trưng** chuyên sâu như chỉ số sinh trưởng tối ưu FAO (`grow_score`), thống kê lịch sử theo giống cây/quốc gia và các chỉ báo stress khí hậu; (5) Khai phá dữ liệu phi giám sát bằng thuật toán **Apriori** (rút trích 67 luật kết hợp) và **K-Means** (phân tách $K=9$ cụm vùng canh tác tối ưu với Silhouette = 0.3158); (6) Huấn luyện, tối ưu siêu tham số và đối chiếu 6 mô hình hồi quy trên tập kiểm tra độc lập theo thời gian (2009–2013), trong đó **XGBoost (Tuned)** đạt hiệu năng vượt trội với **$R^2 = 0.998914$**, **$MAE = 1,488.23\text{ hg/ha}$**, **$MAPE = 1.93\%$** và độ ổn định 5-Fold Cross-Validation **$R^2 = 0.9981$**. Cuối cùng, toàn bộ kết quả phân tích và mô hình dự báo được đóng gói thành ứng dụng Web trực quan bằng **Streamlit**, đảm bảo tính nhất quán tuyệt đối giữa Pipeline Python và giao diện người dùng.

---

## MỤC LỤC

- [TÓM TẮT (ABSTRACT)](#tóm-tắt-abstract)
- [DANH MỤC TỪ VIẾT TẮT](#danh-mục-từ-viết-tắt)
- [CHƯƠNG 1. MỞ ĐẦU](#chương-1-mở-đầu)
  - [1.1. Đặt vấn đề](#11-đặt-vấn-đề)
  - [1.2. Tổng quan tình hình nghiên cứu](#12-tổng-quan-tình-hình-nghiên-cứu)
  - [1.3. Mục đích nghiên cứu](#13-mục-đích-nghiên-cứu)
  - [1.4. Mục tiêu nghiên cứu](#14-mục-tiêu-nghiên-cứu)
  - [1.5. Đối tượng nghiên cứu](#15-đối-tượng-nghiên-cứu)
  - [1.6. Phạm vi nghiên cứu](#16-phạm-vi-nghiên-cứu)
  - [1.7. Cấu trúc báo cáo](#17-cấu-trúc-báo-cáo)
- [CHƯƠNG 2. CƠ SỞ LÝ THUYẾT](#chương-2-cơ-sở-lý-thuyết)
  - [2.1. Các khái niệm nền tảng trong Khai phá dữ liệu](#21-các-khái-niệm-nền-tảng-trong-khai-phá-dữ-liệu)
  - [2.2. Cơ sở lý thuyết Khai phá dữ liệu phi giám sát](#22-cơ-sở-lý-thuyết-khai-phá-dữ-liệu-phi-giám-sát)
  - [2.3. Các mô hình Hồi quy và Phương pháp Đánh giá](#23-các-mô-hình-hồi-quy-và-phương-pháp-đánh-giá)
  - [2.4. Nền tảng công nghệ triển khai hệ thống](#24-nền-tảng-công-nghệ-triển-khai-hệ-thống)
  - [2.5. Tổng kết chương](#25-tổng-kết-chương)
- [CHƯƠNG 3. PHƯƠNG PHÁP NGHIÊN CỨU VÀ TRIỂN KHAI HỆ THỐNG](#chương-3-phương-pháp-nghiên-cứu-và-triển-khai-hệ-thống)
  - [3.1. Thiết kế nghiên cứu và kiến trúc hệ thống](#31-thiết-kế-nghiên-cứu-và-kiến-trúc-hệ-thống)
  - [3.2. Dữ liệu nghiên cứu và tích hợp đa nguồn](#32-dữ-liệu-nghiên-cứu-và-tích-hợp-đa-nguồn)
  - [3.3. Phương pháp tiền xử lý dữ liệu](#33-phương-pháp-tiền-xử-lý-dữ-liệu)
  - [3.4. Phương pháp kỹ thuật đặc trưng (Feature Engineering)](#34-phương-pháp-kỹ-thuật-đặc-trưng-feature-engineering)
  - [3.5. Thiết lập thực nghiệm Khai phá dữ liệu và Mô hình hóa](#35-thiết-lập-thực-nghiệm-khai-phá-dữ-liệu-và-mô-hình-hóa)
  - [3.6. Kiến trúc giao diện Web UI Streamlit và kiểm định nhất quán](#36-kiến-trúc-giao-diện-web-ui-streamlit-và-kiểm-định-nhất-quán)
  - [3.7. Tổng kết chương](#37-tổng-kết-chương)
- [CHƯƠNG 4. KẾT QUẢ VÀ THẢO LUẬN](#chương-4-kết-quả-và-thảo-luận)
  - [4.1. Kết quả phân tích khám phá dữ liệu (EDA) và xu hướng thời gian](#41-kết-quả-phân-tích-khám-phá-dữ-liệu-eda-và-xu-hướng-thời-gian)
  - [4.2. Kết quả khai phá dữ liệu phi giám sát (Apriori & K-Means)](#42-kết-quả-khai-phá-dữ-liệu-phi-giám-sát-apriori--k-means)
  - [4.3. Kết quả huấn luyện và đánh giá mô hình dự báo](#43-kết-quả-huấn-luyện-và-đánh-giá-mô-hình-dự-báo)
  - [4.4. Kết quả triển khai Web UI Streamlit và kiểm định tính nhất quán](#44-kết-quả-triển-khai-web-ui-streamlit-và-kiểm-định-tính-nhất-quán)
  - [4.5. Thảo luận tổng hợp](#45-thảo-luận-tổng-hợp)
- [CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN ĐỀ TÀI](#chương-5-kết-luận-và-hướng-phát-triển-đề-tài)
  - [5.1. Kết luận](#51-kết-luận)
  - [5.2. Những đóng góp của nghiên cứu](#52-những-đóng-góp-của-nghiên-cứu)
  - [5.3. Hạn chế của nghiên cứu](#53-hạn-chế-của-nghiên-cứu)
  - [5.4. Hướng phát triển tiếp theo](#54-hướng-phát-triển-tiếp-theo)
- [TÀI LIỆU THAM KHẢO](#tài-liệu-tham-khảo)
- [TUYÊN BỐ SỬ DỤNG TRÍ TUỆ NHÂN TẠO](#tuyên-bố-sử-dụng-trí-tuệ-nhân-tạo)
- [PHỤ LỤC](#phụ-lục)

---

## DANH MỤC TỪ VIẾT TẮT

| Từ viết tắt | Tên đầy đủ tiếng Anh | Giải thích tiếng Việt |
| :--- | :--- | :--- |
| **CRISP-DM** | Cross-Industry Standard Process for Data Mining | Quy trình chuẩn liên ngành cho Khai phá dữ liệu |
| **CV** | Cross-Validation | Kiểm định chéo |
| **EDA** | Exploratory Data Analysis | Phân tích khám phá dữ liệu |
| **FAO** | Food and Agriculture Organization | Tổ chức Lương thực và Nông nghiệp Liên Hợp Quốc |
| **hg/ha** | Hectogram per Hectare | Đơn vị đo năng suất (1 hg/ha = 0.1 kg/ha = 0.0001 tấn/ha) |
| **IQR** | Interquartile Range | Khoảng tứ phân vị |
| **KDD** | Knowledge Discovery in Databases | Khám phá tri thức trong cơ sở dữ liệu |
| **MAE** | Mean Absolute Error | Sai số tuyệt đối trung bình |
| **MAPE** | Mean Absolute Percentage Error | Sai số phần trăm tuyệt đối trung bình |
| **OLS** | Ordinary Least Squares | Phương pháp bình phương tối thiểu thông thường |
| **$R^2$** | Coefficient of Determination | Hệ số xác định |
| **RMSE** | Root Mean Squared Error | Căn bậc hai sai số toàn phương trung bình |
| **WCSS** | Within-Cluster Sum of Squares | Tổng bình phương khoảng cách trong cụm |
| **XGBoost** | eXtreme Gradient Boosting | Thuật toán tăng cường độ dốc cực hạn |

---

# CHƯƠNG 1. MỞ ĐẦU

## 1.1. Đặt vấn đề

Nông nghiệp đóng vai trò nền tảng trong việc đảm bảo an ninh lương thực và ổn định kinh tế – xã hội trên phạm vi toàn cầu. Tuy nhiên, sản xuất nông nghiệp chịu tác động trực tiếp và ngày càng khó lường từ biến đổi khí hậu (nhiệt độ trung bình gia tăng, lượng mưa phân bố bất thường, hạn hán và ngập úng cục bộ), song song với sự biến động về mức độ thâm canh và sử dụng vật tư nông nghiệp như thuốc bảo vệ thực vật. Việc ước lượng chính xác năng suất cây trồng trước hoặc trong mùa vụ mang lại giá trị thực tiễn cao cho cơ quan quản lý, doanh nghiệp nông nghiệp và người nông dân trong việc điều phối nguồn lực, dự trữ lương thực và tối ưu hóa điều kiện canh tác.

Tuy nhiên, bài toán dự báo năng suất cây trồng trên dữ liệu thực tế gặp phải nhiều thách thức kỹ thuật đặc thù:
1. **Tính đa nguồn và không đồng nhất:** Dữ liệu về sản lượng cây trồng, lượng mưa, nhiệt độ và thuốc trừ sâu thường được thu thập độc lập từ các tổ chức khác nhau (FAO, World Bank, FAOSTAT) với cấu trúc, đơn vị và dải thời gian không trùng khớp hoàn toàn.
2. **Phân phối lệch mạnh và ngoại lai (Skewness & Outliers):** Năng suất giữa các nhóm cây trồng có sự chênh lệch tự nhiên rất lớn (ví dụ: nhóm cây lấy củ như khoai tây, sắn đạt năng suất cao gấp 10–13 lần nhóm ngũ cốc, đậu hạt), khiến các mô hình tuyến tính đơn thuần dễ bị sai lệch nghiêm trọng.
3. **Quan hệ phi tuyến phức tạp:** Các biến khí hậu thô (lượng mưa, nhiệt độ) khi đứng riêng lẻ có tương quan tuyến tính rất thấp với năng suất, bởi mỗi loại cây trồng có một ngưỡng sinh thái tối ưu riêng; chỉ khi vượt quá hoặc thiếu hụt so với ngưỡng này, năng suất mới suy giảm phi tuyến.
4. **Khoảng cách từ nghiên cứu đến ứng dụng:** Các kết quả phân tích dạng mã nguồn hoặc báo cáo tĩnh thường khó tiếp cận đối với người dùng cuối nếu thiếu một giao diện trực quan cho phép tra cứu, tương tác và thử nghiệm dự báo theo kịch bản thực tế.

Xuất phát từ thực tiễn đó, nhóm thực hiện lựa chọn đề tài **"Dự báo Năng suất Cây trồng (Crop Yield Prediction)"** nhằm xây dựng một quy trình khai phá dữ liệu bài bản từ khâu tích hợp dữ liệu, kỹ thuật đặc trưng, khai phá tri thức ẩn đến huấn luyện mô hình dự báo chính xác cao và triển khai thành ứng dụng Web hoàn chỉnh bằng Streamlit.

## 1.2. Tổng quan tình hình nghiên cứu

Bài toán dự báo năng suất cây trồng bằng phương pháp định lượng và học máy (Machine Learning) đã được nghiên cứu rộng rãi theo hai hướng tiếp cận chính:

- **Hướng tiếp cận thống kê và mô hình tuyến tính:** Các nghiên cứu truyền thống thường sử dụng Hồi quy tuyến tính (Linear Regression) hoặc các biến thể có điều chuẩn (Ridge, Lasso) để lượng hóa tác động biên của nhiệt độ, lượng mưa theo thời gian. Ưu điểm của nhóm phương pháp này là tính giải thích cao, nhưng nhược điểm là giả định quan hệ tuyến tính không phản ánh đúng ngưỡng sinh học tối ưu của cây trồng.
- **Hướng tiếp cận học máy phi tuyến và tổ hợp (Ensemble Learning):** Trong những năm gần đây, các thuật toán dựa trên cây quyết định như Random Forest, Gradient Boosting và đặc biệt là **XGBoost** được chứng minh vượt trội trong các bài toán dữ liệu bảng (tabular data) nông nghiệp nhờ khả năng tự động nắm bắt tương tác bậc cao giữa đặc trưng khí hậu, loại cây và khu vực địa lý.
- **Hướng tiếp cận kết hợp Khai phá dữ liệu phi giám sát:** Bên cạnh bài toán dự báo (supervised), nhiều công trình kết hợp **luật kết hợp Apriori** để rút trích các quy luật điều kiện canh tác dẫn đến năng suất cao/thấp và **phân cụm K-Means** để phân vùng sinh thái nông nghiệp, giúp bổ sung góc nhìn diễn giải cho mô hình "hộp đen".

Kế thừa các hướng tiếp cận trên, đề tài không chỉ dừng lại ở việc so sánh các mô hình hồi quy mà còn tích hợp đồng thời cả hai nhánh khai phá dữ liệu (Apriori + K-Means), kỹ thuật đặc trưng dựa trên tri thức nông nghiệp FAO (`grow_score`, các chỉ số stress khí hậu) và đóng gói thành hệ thống Web Dashboard thống nhất.

## 1.3. Mục đích nghiên cứu

Mục đích của đề tài là thiết kế, xây dựng và kiểm định một hệ thống khai phá dữ liệu và dự báo năng suất cây trồng hoàn chỉnh, có độ chính xác cao, tính ổn định và khả năng tái lập (reproducibility) tốt, đồng thời cung cấp giao diện Web UI trực quan phục vụ trình diễn, phân tích dữ liệu đa chiều và dự báo tương tác theo thời gian thực.

## 1.4. Mục tiêu nghiên cứu

Để hiện thực hóa mục đích trên, đề tài đặt ra 5 mục tiêu cụ thể:

1. **Tích hợp và làm sạch dữ liệu:** Kết nối 5 tập dữ liệu thô từ Kaggle/FAO/World Bank thành bộ dữ liệu chuẩn hóa gồm 28,242 mẫu, xử lý các giá trị thiếu, ngoại lai và đảm bảo tính toàn vẹn theo chuỗi thời gian 1990–2013.
2. **Phân tích khám phá (EDA) và Kỹ thuật đặc trưng (Feature Engineering):** Xác định các đặc điểm phân phối, xu hướng tăng trưởng và tương quan; xây dựng hệ thống 44 đặc trưng mới (tương tác, đa thức, thống kê tổng hợp theo giống/vùng, điểm sinh trưởng tối ưu FAO) nhằm nâng cao năng lực biểu diễn dữ liệu cho mô hình.
3. **Khai phá tri thức ẩn (Data Mining):** Áp dụng thuật toán Apriori để tìm tập luật kết hợp giữa điều kiện canh tác và mức năng suất; áp dụng K-Means để phân cụm các vùng sinh thái canh tác và đánh giá chất lượng cụm bằng Elbow và Silhouette Score.
4. **Mô hình hóa và Đánh giá nghiêm ngặt:** Huấn luyện và so sánh 6 mô hình hồi quy (Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost Tuned) theo chiến lược chia tách thời gian (Train: 1990–2008, Test: 2009–2013) nhằm tránh rò rỉ dữ liệu; đánh giá chi tiết theo từng loại cây, dải sai số và tầm quan trọng đặc trưng.
5. **Xây dựng Web UI và Kiểm định tính nhất quán:** Phát triển ứng dụng Web đa trang bằng Streamlit (`app.py` và thư mục `pages/`), kết nối trực tiếp với mô hình đã lưu, đồng thời kiểm tra sự nhất quán 100% giữa Pipeline Python và giao diện Web.

## 1.5. Đối tượng nghiên cứu

Đối tượng nghiên cứu của đề tài gồm:
- **Đối tượng dữ liệu:** Sản lượng thu hoạch (`hg/ha_yield`) của 10 loại cây trồng lương thực chủ lực (*Cassava, Maize, Plantains and others, Potatoes, Rice paddy, Sorghum, Soybeans, Sweet potatoes, Wheat, Yams*) tại 101 quốc gia cùng các yếu tố khí hậu – canh tác đi kèm (`average_rain_fall_mm_per_year`, `avg_temp`, `pesticides_tonnes`, `Year`).
- **Đối tượng phương pháp và công nghệ:** Các kỹ thuật tiền xử lý, biến đổi đặc trưng, thuật toán khai phá luật kết hợp Apriori, thuật toán phân cụm K-Means, 6 mô hình học máy hồi quy (trọng tâm là XGBoost) và nền tảng ứng dụng Web Streamlit.

## 1.6. Phạm vi nghiên cứu

- **Phạm vi không gian và thời gian của dữ liệu:** Bộ dữ liệu Kaggle Crop Yield Prediction tổng hợp từ FAO, World Bank và FAOSTAT trong giai đoạn **1990–2013** (24 năm liên tục), trên phạm vi **101 quốc gia** và **10 loại cây trồng**, tổng cộng **28,242 dòng dữ liệu**.
- **Phạm vi thực nghiệm và đánh giá:** Đánh giá mô hình dự báo sử dụng phương pháp chia tách theo mốc thời gian (quá khứ 1990–2008 dùng để huấn luyện; tương lai 2009–2013 dùng để kiểm thử độc lập).
- **Phạm vi triển khai hệ thống:** Hệ thống chạy cục bộ (local deployment) trên môi trường Python thông qua pipeline tự động hóa (`scripts/run_pipeline.py`), bộ mã nguồn mô-đun hóa (`src/`) và giao diện Web Streamlit (`app.py`).

## 1.7. Cấu trúc báo cáo

Ngoài phần Mở đầu, Danh mục, Tài liệu tham khảo và Phụ lục, nội dung chính của báo cáo được tổ chức thành 5 chương theo trình tự logic nghiên cứu khoa học:

- **Chương 1. Mở đầu:** Trình bày bối cảnh, tính cấp thiết, tổng quan tình hình nghiên cứu, mục đích, mục tiêu, đối tượng, phạm vi và cấu trúc báo cáo.
- **Chương 2. Cơ sở lý thuyết:** Hệ thống hóa các khái niệm nền tảng về Khai phá dữ liệu, tiền xử lý, kỹ thuật đặc trưng, thuật toán Apriori, K-Means, các mô hình hồi quy (Linear, Ridge, Lasso, Random Forest, Gradient Boosting, XGBoost), các độ đo đánh giá và nền tảng Streamlit.
- **Chương 3. Phương pháp nghiên cứu:** Mô tả chi tiết kiến trúc hệ thống, đặc tả bộ dữ liệu, quy trình thu thập – tích hợp, các bước tiền xử lý, công thức thiết kế 44 đặc trưng, kịch bản thực nghiệm khai phá, huấn luyện và kiến trúc giao diện Web UI.
- **Chương 4. Kết quả và thảo luận:** Trình bày và phân tích các kết quả EDA, luật kết hợp Apriori, 9 cụm K-Means, bảng đối chiếu 6 mô hình, phân tích sâu XGBoost Tuned, kiểm định tính nhất quán giữa Pipeline – Streamlit và minh họa giao diện Demo.
- **Chương 5. Kết luận và hướng phát triển đề tài:** Tổng kết các kết quả và đóng góp đạt được, chỉ ra những hạn chế hiện tại của dữ liệu/mô hình và đề xuất hướng mở rộng trong tương lai.

---

# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT

## 2.1. Các khái niệm nền tảng trong Khai phá dữ liệu

### 2.1.1. Khai phá dữ liệu (Data Mining) và quy trình CRISP-DM

**Khai phá dữ liệu (Data Mining)** là quá trình trích xuất các mẫu (patterns), quy luật, mối tương quan và tri thức có giá trị, mới mẻ và có ích từ tập dữ liệu kích thước lớn, thông qua sự kết hợp giữa thống kê, học máy (Machine Learning) và hệ quản trị cơ sở dữ liệu. Trong quy trình khám phá tri thức (KDD), khai phá dữ liệu là bước cốt lõi nằm giữa khâu tiền xử lý dữ liệu và khâu đánh giá/diễn giải tri thức.

Trong thực hành kỹ thuật, quy trình **CRISP-DM** *(Cross-Industry Standard Process for Data Mining)* được sử dụng rộng rãi làm khung chuẩn gồm 6 pha lặp lại:
1. *Hiểu nghiệp vụ (Business Understanding):* Xác định bài toán nông nghiệp và mục tiêu dự báo năng suất.
2. *Hiểu dữ liệu (Data Understanding):* Thu thập dữ liệu đa nguồn, thực hiện EDA để nắm phân phối và chất lượng dữ liệu.
3. *Chuẩn bị dữ liệu (Data Preparation):* Làm sạch, xử lý ngoại lai, biến đổi và tạo đặc trưng mới.
4. *Mô hình hóa (Modeling):* Áp dụng các thuật toán khai phá (Apriori, K-Means) và học máy (Regression/Ensemble).
5. *Đánh giá (Evaluation):* Đối chiếu hiệu năng trên tập kiểm tra độc lập và kiểm tra tính phù hợp với mục tiêu đề ra.
6. *Triển khai (Deployment):* Đưa mô hình và kết quả phân tích lên giao diện ứng dụng phục vụ người dùng cuối.

### 2.1.2. Học có giám sát (Supervised Learning) và Học phi giám sát (Unsupervised Learning)

- **Học có giám sát (Supervised Learning):** Là nhóm bài toán học hàm ánh xạ $f: \mathcal{X} \to \mathcal{Y}$ từ tập dữ liệu có gán nhãn $\{(\mathbf{x}_i, y_i)\}_{i=1}^N$. Khi biến mục tiêu $y_i \in \mathbb{R}$ là giá trị liên tục (như năng suất cây trồng tính bằng `hg/ha`), bài toán thuộc dạng **Hồi quy (Regression)**.
- **Học phi giám sát (Unsupervised Learning):** Là nhóm bài toán chỉ làm việc với dữ liệu đầu vào $\{\mathbf{x}_i\}_{i=1}^N$ không có nhãn mục tiêu, nhằm tự động tìm ra cấu trúc tiềm ẩn bên trong dữ liệu. Hai đại diện tiêu biểu được áp dụng trong đề tài là **Khai phá luật kết hợp** (tìm điều kiện đồng xuất hiện) và **Phân cụm** (gom nhóm đối tượng tương đồng).

### 2.1.3. Cơ sở lý thuyết về Tiền xử lý và Kỹ thuật Đặc trưng (Feature Engineering)

Chất lượng đầu vào quyết định trực tiếp trần hiệu năng của mô hình học máy. Các kỹ thuật nền tảng được sử dụng gồm:

1. **Xử lý ngoại lai bằng Winsorization:** Thay vì xóa bỏ các giá trị cực đoan (làm mất dữ liệu chuỗi thời gian), kỹ thuật Winsorize giới hạn các giá trị vượt ngưỡng phân vị (ví dụ $Q_1 - 1.5 \times IQR$ hoặc phân vị cao) về ngưỡng biên hợp lệ, giúp ổn định phương sai mà vẫn bảo toàn số lượng mẫu.
2. **Biến đổi Logarit (`log1p` và `expm1`):** Với biến mục tiêu bị lệch phải nặng (right-skewed), phép biến đổi:
   $$y_{\log} = \ln(1 + y)$$
   giúp kéo phân phối về gần phân phối chuẩn, giảm tác động của các giá trị năng suất quá lớn lên hàm mất mát bình phương. Khi suy diễn (inference), giá trị dự báo được khôi phục về thang đo gốc qua hàm nghịch đảo:
   $$\hat{y} = \exp(\hat{y}_{\log}) - 1$$
3. **Chuẩn hóa Z-score (StandardScaler):** Đưa các đặc trưng về phân phối có trung bình $\mu = 0$ và độ lệch chuẩn $\sigma = 1$:
   $$z = \frac{x - \mu}{\sigma}$$
   giúp các thuật toán nhạy với thang đo (như Linear/Ridge/Lasso và K-Means) hội tụ nhanh và không bị chi phối bởi biến có đơn vị lớn.
4. **Rời rạc hóa dữ liệu (Discretization / Binning):** Chuyển đổi các biến liên tục (năng suất, lượng mưa, nhiệt độ, thuốc trừ sâu) thành các nhãn rời rạc (ví dụ: *Low / Medium / High* hoặc *Dry / Moderate / Wet*) dựa trên phân vị hoặc ngưỡng miền ứng dụng để làm đầu vào cho thuật toán khai phá luật kết hợp Apriori.
5. **Kỹ thuật đặc trưng dựa trên tri thức miền (Domain Feature Engineering):** Tạo biến tương tác (tích, tỉ số), biến đa thức, thống kê tổng hợp theo nhóm (Group Mean/Std) và hàm suy giảm mũ đo mức độ phù hợp khí hậu so với điều kiện tối ưu của từng giống cây trồng.

---

## 2.2. Cơ sở lý thuyết Khai phá dữ liệu phi giám sát

### 2.2.1. Khai phá luật kết hợp và Thuật toán Apriori

**Bài toán khai phá luật kết hợp (Association Rule Mining)** nhằm tìm ra các mối liên hệ đồng xuất hiện có ý nghĩa giữa các mục (items) trong cơ sở dữ liệu giao dịch. Cho tập các mục $I = \{i_1, i_2, \dots, i_m\}$ và tập giao dịch $D = \{T_1, T_2, \dots, T_n\}$ với $T_k \subseteq I$. Một luật kết hợp có dạng:
$$X \Rightarrow Y, \quad \text{với } X, Y \subseteq I \text{ và } X \cap Y = \emptyset$$
trong đó $X$ gọi là **tiền đề (Antecedent)** và $Y$ gọi là **hệ quả (Consequent)**.

Ba độ đo cơ bản để lượng hóa chất lượng của một luật kết hợp gồm:

1. **Độ hỗ trợ (Support):** Tỉ lệ giao dịch chứa đồng thời cả $X$ và $Y$ trên toàn bộ tập dữ liệu, phản ánh mức độ phổ biến của luật:
   $$\text{Support}(X \Rightarrow Y) = P(X \cup Y) = \frac{\text{Số giao dịch chứa } X \cup Y}{|D|}$$
2. **Độ tin cậy (Confidence):** Xác suất có điều kiện xuất hiện $Y$ khi đã biết $X$ xảy ra, phản ánh độ mạnh của phép suy diễn:
   $$\text{Confidence}(X \Rightarrow Y) = P(Y \mid X) = \frac{\text{Support}(X \cup Y)}{\text{Support}(X)}$$
3. **Độ nâng (Lift):** Tỉ số giữa độ tin cậy của luật và xác suất xuất hiện ngẫu nhiên của $Y$:
   $$\text{Lift}(X \Rightarrow Y) = \frac{\text{Confidence}(X \Rightarrow Y)}{\text{Support}(Y)} = \frac{P(X \cup Y)}{P(X) \cdot P(Y)}$$
   - $\text{Lift} > 1$: $X$ và $Y$ có tương quan dương (sự xuất hiện của $X$ làm tăng khả năng xảy ra $Y$).
   - $\text{Lift} = 1$: $X$ và $Y$ độc lập thống kê.
   - $\text{Lift} < 1$: $X$ và $Y$ có tương quan âm.

**Thuật toán Apriori** (Agrawal & Srikant, 1994) giải bài toán tìm tập mục phổ biến (Frequent Itemsets) thỏa $\text{Support} \ge \text{min\_support}$ dựa trên **nguyên lý đóng (Apriori Property / Downward Closure)**: *Mọi tập con khác rỗng của một tập mục phổ biến đều phải là tập mục phổ biến; ngược lại, nếu một tập mục không phổ biến thì mọi tập cha chứa nó cũng không phổ biến*. Nhờ tính chất tỉa nhánh này, Apriori giảm đáng kể không gian tìm kiếm trước khi sinh luật thỏa ngưỡng $\text{min\_confidence}$.

### 2.2.2. Phân cụm dữ liệu và Thuật toán K-Means

**Phân cụm dữ liệu (Clustering)** là quá trình phân chia tập dữ liệu thành $K$ nhóm (cụm) sao cho các điểm trong cùng một cụm có độ tương đồng cao nhất và các điểm thuộc các cụm khác nhau có độ khác biệt lớn nhất.

**Thuật toán K-Means** phân hoạch $N$ điểm dữ liệu $\{\mathbf{x}_1, \dots, \mathbf{x}_N\}$ thành $K$ cụm $C = \{C_1, C_2, \dots, C_K\}$ với tâm cụm $\boldsymbol{\mu}_k$ sao cho cực tiểu hóa hàm mục tiêu **tổng bình phương khoảng cách trong cụm (WCSS / Inertia)**:
$$J = \sum_{k=1}^{K} \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2$$

Quy trình lặp của K-Means (với khởi tạo thông minh `k-means++` để tránh hội tụ vào cực tiểu địa phương xấu) gồm 2 bước chính cho tới khi tâm cụm hội tụ:
1. **Bước gán cụm (Assignment):** Gán mỗi điểm $\mathbf{x}_i$ vào cụm có tâm gần nhất theo khoảng cách Euclid: $c_i = \arg\min_k \|\mathbf{x}_i - \boldsymbol{\mu}_k\|_2^2$.
2. **Bước cập nhật tâm (Update):** Tính lại tọa độ tâm cụm bằng trung bình cộng các điểm thuộc cụm: $\boldsymbol{\mu}_k = \frac{1}{|C_k|} \sum_{\mathbf{x}_i \in C_k} \mathbf{x}_i$.

Để xác định số cụm tối ưu $K$, hai phương pháp chuẩn được kết hợp:
- **Phương pháp Khuỷu tay (Elbow Method):** Vẽ đồ thị WCSS (Inertia) theo $K$ và tìm điểm uốn nơi tốc độ giảm WCSS chậm lại rõ rệt.
- **Hệ số Silhouette (Silhouette Score):** Đo mức độ gắn kết trong cụm so với độ tách biệt với cụm lân cận gần nhất. Với mỗi điểm $i$:
  $$s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}} \in [-1, 1]$$
  trong đó $a(i)$ là khoảng cách trung bình từ $i$ tới các điểm cùng cụm, và $b(i)$ là khoảng cách trung bình nhỏ nhất từ $i$ tới các điểm ở cụm khác. Giá trị trung bình Silhouette càng cao (gần 1) chứng tỏ cấu trúc phân cụm càng rõ nét.

---

## 2.3. Các mô hình Hồi quy và Phương pháp Đánh giá

### 2.3.1. Các mô hình Hồi quy Tuyến tính (Baseline Models)

Mô hình hồi quy tuyến tính giả định biến mục tiêu $y$ là tổ hợp tuyến tính của các đặc trưng $\mathbf{x} \in \mathbb{R}^p$:
$$\hat{y} = w_0 + \sum_{j=1}^{p} w_j x_j = w_0 + \mathbf{w}^T \mathbf{x}$$

- **Linear Regression (OLS):** Tìm trọng số $\mathbf{w}$ cực tiểu hóa tổng bình phương phần dư:
  $$\min_{\mathbf{w}} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$
- **Ridge Regression (Điều chuẩn $L_2$):** Bổ sung thành phần phạt $\alpha \|\mathbf{w}\|_2^2$ vào hàm mất mát:
  $$\min_{\mathbf{w}} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$
  giúp co nhỏ trọng số, giảm hiện tượng đa cộng tuyến (multicollinearity) giữa các đặc trưng khí hậu và đặc trưng dẫn xuất.
- **Lasso Regression (Điều chuẩn $L_1$):** Bổ sung thành phần phạt $\alpha \|\mathbf{w}\|_1$:
  $$\min_{\mathbf{w}} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} |w_j|$$
  có khả năng triệt tiêu một số trọng số về đúng 0, qua đó thực hiện chọn lọc đặc trưng tự động.

### 2.3.2. Các mô hình Tổ hợp dạng cây (Tree-based Ensemble Models)

Do các mô hình tuyến tính bị giới hạn trước các quan hệ phi tuyến, nhóm thuật toán **Ensemble Learning** kết hợp nhiều cây quyết định hồi quy (CART) giúp nâng cao độ chính xác và khả năng tổng quát hóa:

- **Random Forest Regressor (Bagging):** Xây dựng song song $B$ cây quyết định độc lập trên các mẫu bootstrap của tập huấn luyện, tại mỗi nút chia chỉ xét một tập con ngẫu nhiên các đặc trưng. Kết quả dự báo cuối cùng là trung bình cộng của tất cả các cây:
  $$\hat{y}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x})$$
  Cơ chế này giúp giảm mạnh phương sai (variance) và hạn chế overfitting.
- **Gradient Boosting Regressor (Boosting):** Xây dựng các cây quyết định một cách tuần tự; mỗi cây mới $h_m(\mathbf{x})$ được huấn luyện để khớp với phần dư (gradient âm của hàm mất mát) do tổng các cây trước đó để lại:
  $$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})$$
  với $\eta \in (0, 1]$ là tốc độ học (learning rate). Nhờ vậy, mô hình giảm dần độ chệch (bias) qua từng vòng lặp.

### 2.3.3. Thuật toán XGBoost (eXtreme Gradient Boosting)

**XGBoost** (Chen & Guestrin, 2016) là phiên bản cải tiến vượt trội của Gradient Boosting về cả độ chính xác lẫn tốc độ tính toán. Tại bước lặp thứ $t$, XGBoost cực tiểu hóa hàm mục tiêu có điều chuẩn:
$$\mathcal{L}^{(t)} = \sum_{i=1}^{N} l\left(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\right) + \Omega(f_t)$$
trong đó thành phần điều chuẩn $\Omega(f_t)$ kiểm soát độ phức tạp của cây thông qua số nút lá $T$ và trọng số nút lá $w_j$:
$$\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

Bằng phép khai triển Taylor bậc hai quanh $\hat{y}_i^{(t-1)}$ với đạo hàm bậc nhất $g_i = \partial_{\hat{y}^{(t-1)}} l(y_i, \hat{y}^{(t-1)})$ và bậc hai $h_i = \partial^2_{\hat{y}^{(t-1)}} l(y_i, \hat{y}^{(t-1)})$, trọng số tối ưu tại mỗi nút lá $j$ và độ giảm hàm mất mát (Gain) khi tách nút được tính giải tích chính xác, kết hợp cơ chế *Shrinkage*, *Column/Row Subsampling* và thuật toán *Histogram (`tree_method="hist"`)* giúp mô hình đạt tốc độ huấn luyện nhanh và chống quá khớp hiệu quả.

Để tìm bộ siêu tham số tối ưu cho XGBoost (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`, `min_child_weight`), đề tài áp dụng **RandomizedSearchCV** kết hợp **5-Fold Cross-Validation**, cho phép khám phá không gian tham số rộng với chi phí tính toán hợp lý và đánh giá độ ổn định mô hình trên nhiều lát cắt dữ liệu.

### 2.3.4. Các độ đo đánh giá mô hình hồi quy

Hiệu năng dự báo được lượng hóa bằng 4 độ đo chuẩn mực kết hợp phân tích dải sai số:

1. **Hệ số xác định ($R^2$):** Đo tỉ lệ phương sai của biến mục tiêu được mô hình giải thích (tính trên thang log phù hợp với hàm mục tiêu huấn luyện):
   $$R^2 = 1 - \frac{\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{N}(y_i - \bar{y})^2}$$
2. **Sai số tuyệt đối trung bình (MAE):** Đo độ lệch trung bình theo đúng đơn vị năng suất gốc (`hg/ha`), ít nhạy với ngoại lai:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
3. **Căn bậc hai sai số toàn phương trung bình (RMSE):** Phạt nặng hơn các mẫu có sai số dự báo lớn:
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$
4. **Sai số phần trăm tuyệt đối trung bình (MAPE):** Cho biết mức độ sai lệch tương đối tính theo phần trăm:
   $$\text{MAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \left|\frac{y_i - \hat{y}_i}{y_i + 1}\right|$$
5. **Phân tích dải sai số (Error Bands):** Thống kê tỉ lệ phần trăm mẫu kiểm tra rơi vào các ngưỡng sai số tương đối $\pm 5\%, \pm 10\%, \pm 15\%, \pm 20\%, \pm 25\%, \pm 30\%$, phản ánh trực quan mức độ tin cậy của mô hình khi triển khai thực tế.

---

## 2.4. Nền tảng công nghệ triển khai hệ thống

Để chuyển hóa quy trình nghiên cứu từ mã nguồn thử nghiệm sang một sản phẩm phân tích dữ liệu hoàn chỉnh, hệ thống sử dụng hệ sinh thái Python chuẩn công nghiệp:
- **Xử lý dữ liệu & Tính toán khoa học:** `pandas`, `numpy`, `scipy`.
- **Khai phá dữ liệu & Học máy:** `mlxtend` (Apriori, Association Rules), `scikit-learn` (StandardScaler, K-Means, Baseline/Ensemble Models, Metrics), `xgboost` (XGBRegressor).
- **Trực quan hóa dữ liệu:** `plotly` (biểu đồ tương tác động trên Web UI).
- **Xây dựng ứng dụng Web Dashboard:** **Streamlit** — framework mã nguồn mở cho phép xây dựng nhanh ứng dụng web khoa học dữ liệu bằng thuần Python, hỗ trợ kiến trúc đa trang (`pages/`), thanh điều hướng Sidebar, cơ chế lưu đệm dữ liệu và mô hình (`@st.cache_data`, `@st.cache_resource`) giúp phản hồi dự báo tức thời.

---

## 2.5. Tổng kết chương

Chương 2 đã hệ thống hóa đầy đủ cơ sở lý thuyết phục vụ bài toán dự báo năng suất cây trồng, bao gồm: quy trình chuẩn CRISP-DM, các kỹ thuật biến đổi dữ liệu và kỹ thuật đặc trưng cho dữ liệu nông nghiệp lệch phải, nền tảng thuật toán khai phá phi giám sát (Apriori và K-Means), các mô hình học máy có giám sát từ tuyến tính đến tổ hợp cây quyết định (trọng tâm là XGBoost), bộ chỉ số đánh giá định lượng và nền tảng triển khai Web UI bằng Streamlit. Đây là cơ sở học thuật trực tiếp để thiết kế quy trình thực nghiệm và kiến trúc hệ thống được trình bày chi tiết trong Chương 3.


---

# CHƯƠNG 3. PHƯƠNG PHÁP NGHIÊN CỨU VÀ TRIỂN KHAI HỆ THỐNG

## 3.1. Thiết kế nghiên cứu và kiến trúc hệ thống

Nghiên cứu được thiết kế theo hướng **thực nghiệm định lượng kết hợp kỹ thuật phần mềm mô-đun hóa**, bám sát 6 giai đoạn của quy trình CRISP-DM và mở rộng thêm tầng triển khai Web UI. Toàn bộ hệ thống được chia thành 3 tầng tách biệt:

1. **Tầng Dữ liệu & Lưu trữ (`data/`, `outputs/`):**
   - `data/raw/`: Lưu trữ 5 tệp dữ liệu gốc từ Kaggle.
   - `data/processed/`: Lưu dữ liệu đã làm sạch (`crop_yield_processed.csv`), ma trận đặc trưng đã chuẩn hóa (`crop_yield_features.csv`), siêu dữ liệu (`meta.json`) và tham số chuẩn hóa (`scaler_params.json`).
   - `outputs/models/`: Lưu mô hình tốt nhất đã huấn luyện (`xgb_best_model.pkl`).
   - `outputs/reports/`: Lưu toàn bộ kết quả định lượng dưới dạng JSON (`final_report.json`, `model_comparison.json`, `apriori_rules.json`, `cluster_summary.json`, `feature_importance.json`).
2. **Tầng Xử lý & Pipeline (`src/`, `scripts/`):**
   - Toàn bộ phân tích, tiền xử lý, khai phá và huấn luyện được thực hiện bằng các mô-đun Python tái sử dụng.
   - Bộ mã nguồn tái sử dụng `src/` gồm các mô-đun: `data/loader.py`, `features/engineering.py`, `mining/miner.py`, `models/trainer.py`, `evaluation/evaluator.py` và `ui_helpers.py`.
   - Tệp điều phối `scripts/run_pipeline.py` chạy toàn bộ hoặc từng bước hoàn toàn bằng Python.
3. **Tầng Ứng dụng Web UI (`app.py`, `pages/`):**
   - Giao diện tương tác đa trang xây dựng bằng **Streamlit** kết nối trực tiếp với tầng `outputs/` và `data/processed/`, cho phép tra cứu trực quan và dự báo theo thời gian thực.

```
[5 File CSV (data/raw/)]
         │
         ▼
01. Data Preparation (loader.py) ──► Tích hợp, làm sạch ban đầu
         │
         ▼
02. EDA ───────────────────────────► Phân phối, xu hướng 1990–2013, tương quan
         │
         ▼
03. Preprocessing ─────────────────► Winsorize, log1p, mã hóa, rời rạc hóa
         │
         ▼
04. Feature Engineering ───────────► 44 đặc trưng (grow_score, stats, stress) + StandardScaler
         │
         ├──► 05. Mining (miner.py) ──► Apriori (87 luật) + K-Means (K=9 cụm)
         │
         └──► 06. Modeling (trainer.py & evaluator.py) ──► 6 mô hình, XGBoost Tuned
                                                                   │
                                                                   ▼
                                                     [Web UI Streamlit (app.py + 5 pages)]
```

## 3.2. Dữ liệu nghiên cứu và tích hợp đa nguồn

Bộ dữ liệu sử dụng là **Kaggle Crop Yield Prediction Dataset** tổng hợp từ 3 tổ chức quốc tế uy tín (FAO, World Bank, FAOSTAT), gồm 5 tệp CSV đầu vào:

| Tệp dữ liệu | Mô tả nội dung | Số dòng xấp xỉ | Nguồn gốc |
| :--- | :--- | :--- | :--- |
| `yield_df.csv` | Tập dữ liệu đã ghép sẵn phục vụ đối chiếu | ~28,200 | Kaggle |
| `yield.csv` | Sản lượng thu hoạch theo quốc gia/loại cây từ 1961 | ~56,700 | FAO |
| `pesticides.csv` | Lượng thuốc trừ sâu sử dụng (1990–2016) | ~4,350 | FAO |
| `rainfall.csv` | Lượng mưa trung bình năm (1985–2017) | ~6,730 | World Bank |
| `temperature.csv` | Nhiệt độ trung bình theo năm (1743–2013) | ~71,300 | FAOSTAT |

Trong mô-đun `src/data/loader.py`, hàm `merge_datasets()` thực hiện lọc khung thời gian giao nhau **1990–2013** (24 năm), chuẩn hóa tên cột, tính trung bình năm cho nhiệt độ và thuốc trừ sâu theo cặp `(Area, Year)`, sau đó ghép lần lượt (`left merge`) theo khóa `(Area, Year)` và loại bỏ các bản ghi thiếu biến mục tiêu `hg/ha_yield`. Tập dữ liệu chuẩn hóa thu được gồm **28,242 dòng** và **7 thuộc tính gốc**:

- `Area`: Tên quốc gia (**101 quốc gia** trên toàn cầu).
- `Item`: Loại cây trồng (**10 loại cây**: *Cassava, Maize, Plantains and others, Potatoes, Rice paddy, Sorghum, Soybeans, Sweet potatoes, Wheat, Yams*).
- `Year`: Năm quan sát (**1990–2013**).
- `hg/ha_yield`: Năng suất thu hoạch tính theo `hg/ha` (**biến mục tiêu**).
- `average_rain_fall_mm_per_year`: Lượng mưa trung bình năm (`mm/năm`).
- `pesticides_tonnes`: Lượng thuốc trừ sâu sử dụng (`tấn`).
- `avg_temp`: Nhiệt độ trung bình năm (`°C`).

## 3.3. Phương pháp tiền xử lý dữ liệu

Quá trình tiền xử lý trong pipeline thực hiện các bước chuẩn hóa nhằm đảm bảo tính ổn định cho cả khai phá luật kết hợp và mô hình hồi quy:

1. **Làm sạch và ép kiểu dữ liệu:** Loại bỏ khoảng trắng dư thừa ở tên cột, chuyển đổi các cột số (`average_rain_fall_mm_per_year`, `avg_temp`) sang kiểu `numeric` và xử lý giá trị thiếu bằng giá trị trung vị (median).
2. **Xử lý ngoại lai (Winsorization):** Cắt ngưỡng các giá trị năng suất cực đoan vượt ngoài giới hạn hợp lý (trên 500,000 hg/ha) để giảm nhiễu mà không làm mất bản ghi chuỗi thời gian.
3. **Biến đổi biến mục tiêu:** Tạo cột `log_yield = np.log1p(hg/ha_yield)` nhằm khắc phục độ lệch phải rất mạnh của phân phối năng suất gốc.
4. **Mã hóa biến phân loại (Label Encoding):** Chuyển đổi `Area` thành `Area_enc` ($0 \dots 100$) và `Item` thành `Item_enc` ($0 \dots 9$).
5. **Rời rạc hóa dữ liệu (Categorization):** Chia các biến liên tục thành các nhóm phục vụ thuật toán Apriori:
   - `yield_cat`: *Low*, *Medium*, *High* (phân chia cân bằng theo tam phân vị ~33%–34%–33%).
   - `rain_cat`: *Dry*, *Moderate*, *Wet*.
   - `temp_cat`: *Cold*, *Temperate*, *Hot*.
   - `pest_cat`: *LowPest*, *MedPest*, *HighPest*.

## 3.4. Phương pháp kỹ thuật đặc trưng (Feature Engineering)

Để khắc phục hiện tượng các biến gốc có tương quan tuyến tính rất thấp với năng suất, bước Feature Engineering trong `src/features/engineering.py` xây dựng tổng cộng **44 đặc trưng** chia làm 6 nhóm:

| Nhóm đặc trưng | Số lượng | Các đặc trưng tiêu biểu & Ý nghĩa |
| :--- | :--- | :--- |
| **1. Biến gốc & Biến đổi cơ bản** | 10 | `Year`, `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`, `Area_enc`, `Item_enc`, `log_pesticides`, `log_rain`, `year_norm`, `decade`. |
| **2. Đặc trưng tương tác** | 5 | `rain_x_temp` ($R \times T$), `pest_x_rain` ($\ln(1+P)\cdot\ln(1+R)$), `pest_x_temp`, `rain_per_temp` ($R/(|T|+1)$), `temp_rain_ratio` ($T/(\ln(1+R)+1)$). |
| **3. Đặc trưng đa thức & phi tuyến** | 5 | `rain_sq` ($R^2$), `temp_sq` ($T^2$), `pest_sq` ($\ln(1+P)^2$), `rain_cb` ($\sqrt{R}$), `temp_abs` ($|T - \bar{T}|$). |
| **4. Thống kê tổng hợp theo nhóm** | 11 | Trung bình và độ lệch chuẩn của mưa, nhiệt độ, thuốc trừ sâu theo từng loại cây (`aver_crop_mean/std`, `avg__crop_mean/std`, `pest_crop_mean/std`) và theo từng quốc gia (`aver_area_mean/std`, `avg__area_mean/std`), cùng độ lệch năng suất tương đối `yield_vs_crop_mean`. |
| **5. Tri thức nông nghiệp FAO & Stress** | 9 | `grow_score` $= \exp(-|R - R_{\text{opt}}|/500)\cdot\exp(-|T - T_{\text{opt}}|/8)$, `rain_dev_from_opt`, `temp_dev_from_opt`, các cờ cảnh báo cực đoan (`heat_stress` khi $T>32^\circ\text{C}$, `drought_stress` khi $R<250\text{ mm}$, `flood_risk` khi $R>2500\text{ mm}$, `frost_risk` khi $T<5^\circ\text{C}$), `stress_count`, và cờ phân nhóm cây lấy củ cao sản `is_high_yield_crop`. |
| **6. Đặc trưng thời gian** | 4 | `years_since_1990`, `is_modern` ($\text{Year} \ge 2005$), `decade_2000s`, `decade_2010s`. |

Bảng điều kiện khí hậu tối ưu theo tài liệu FAO (`CROP_OPT`) được tích hợp trực tiếp vào `scaler_params.json` cho cả 10 loại cây (ví dụ: *Potatoes*: 550 mm / 17°C; *Rice, paddy*: 1,500 mm / 27°C; *Wheat*: 450 mm / 15°C; *Maize*: 700 mm / 22°C; *Cassava*: 1,200 mm / 28°C). Sau khi tạo đặc trưng, toàn bộ biến liên tục được chuẩn hóa bằng `StandardScaler` và lưu tham số $(\mu, \sigma)$ vào `data/processed/scaler_params.json`.

## 3.5. Thiết lập thực nghiệm Khai phá dữ liệu và Mô hình hóa

### 3.5.1. Thiết lập Khai phá Luật kết hợp (Apriori)

Mỗi dòng dữ liệu được chuyển đổi thành một giao dịch gồm 5 hạng mục: `[crop_X, rain_X, temp_X, pest_X, yield_X]` thông qua `TransactionEncoder` (`src/mining/miner.py`). Thuật toán Apriori được cấu hình với:
- `min_support = 0.04` (xuất hiện trong tối thiểu 4% tổng số giao dịch, tương đương $\ge 1,130$ mẫu).
- `min_confidence = 0.45` (độ tin cậy tối thiểu 45%).
- `max_len = 5`.
Các luật sinh ra được sắp xếp giảm dần theo `lift` và phân tách riêng nhóm luật có hệ quả `yield_High` và `yield_Low`.

### 3.5.2. Thiết lập Phân cụm Vùng trồng (K-Means)

Dữ liệu phân cụm sử dụng 4 thuộc tính chuẩn hóa bằng `StandardScaler`: `[hg/ha_yield, average_rain_fall_mm_per_year, pesticides_tonnes, avg_temp]`. Hệ thống khảo sát $K \in [2, 10]$ với thuật toán K-Means (`n_init=10`, `random_state=42`) để ghi nhận đường cong Inertia (Elbow) và Silhouette Score nhằm chọn $K$ tối ưu.

### 3.5.3. Chiến lược Chia tập Train/Test và Huấn luyện Mô hình Hồi quy

Để mô phỏng đúng bài toán dự báo tương lai và **ngăn chặn hoàn toàn rò rỉ dữ liệu thời gian (Data Leakage)**, tập dữ liệu được chia theo mốc năm thay vì chia ngẫu nhiên:
- **Tập huấn luyện (Train set):** Các năm **1990–2008**, gồm **21,991 mẫu** (~77.9%).
- **Tập kiểm tra (Test set):** Các năm **2009–2013**, gồm **6,251 mẫu** (~22.1%).

Sáu mô hình hồi quy được huấn luyện trên biến mục tiêu `log_yield` (`src/models/trainer.py`):
1. **Linear Regression** (OLS).
2. **Ridge Regression** ($\alpha = 10$).
3. **Lasso Regression** ($\alpha = 0.01$, `max_iter = 5000`).
4. **Random Forest Regressor** (`n_estimators = 200`, `max_depth = 12`, `min_samples_leaf = 3`).
5. **Gradient Boosting Regressor** (`n_estimators = 200`, `max_depth = 5`, `learning_rate = 0.05`, `subsample = 0.8`).
6. **XGBoost (Tuned):** Tinh chỉnh bằng `RandomizedSearchCV` (`n_iter = 20`, `cv = 5`, `scoring = 'r2'`, `tree_method = 'hist'`) trên không gian siêu tham số gồm `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda` và `min_child_weight`.

## 3.6. Kiến trúc giao diện Web UI Streamlit và kiểm định nhất quán

Ứng dụng Web được xây dựng với kiến trúc đa trang (`app.py` + 5 trang trong `pages/`) kết nối qua tầng trợ giúp `src/ui_helpers.py`:

| Tệp / Trang | Chức năng chính |
| :--- | :--- |
| `app.py` (Trang chủ) | Hiển thị KPI tổng quan (28,242 mẫu, 101 quốc gia, 10 loại cây, $R^2$, MAE), mục tiêu đề tài, sơ đồ pipeline, bảng tổng kết mô hình và hướng dẫn điều hướng. |
| `pages/1_📊_EDA.py` | Bộ lọc tương tác (quốc gia, cây trồng, khoảng năm), biểu đồ phân bố `hg/ha` vs `log_yield`, xu hướng 24 năm, xếp hạng quốc gia/loại cây, ma trận tương quan và biểu đồ gốc. |
| `pages/2_⛏️_Data_Mining.py` | Tab Apriori (lọc theo hệ quả High/Low, thanh trượt Support/Confidence/Lift, biểu đồ phân tán tương tác) và Tab K-Means (hồ sơ 9 cụm, biểu đồ so sánh khí hậu/năng suất). |
| `pages/3_⚙️_Preprocessing_FeatureEngineering.py` | Trình bày quy trình làm sạch, Winsorization, mã hóa/rời rạc hóa, giải thích 44 đặc trưng và trực quan hóa `grow_score`. |
| `pages/4_📈_Model_Evaluation.py` | Đối chiếu 6 mô hình, cấu hình siêu tham số tối ưu của XGBoost, 5-Fold CV, phân tích dải sai số (Error Bands), đánh giá theo 10 loại cây và Top 20 Feature Importance. |
| `pages/5_🔮_Prediction.py` | Kịch bản thử nghiệm nhanh (4 preset), biểu mẫu nhập thông số đầu vào, suy diễn tức thời với `xgb_best_model.pkl`, quy đổi đơn vị (`hg/ha`, `tạ/ha`, `tấn/ha`), đồng hồ Gauge và cảnh báo stress khí hậu FAO. |

Để đảm bảo không xảy ra sai lệch giữa Pipeline và Web UI, kịch bản kiểm định tự động `scripts/verify_consistency.py` được xây dựng để kiểm tra 5 khía cạnh: (1) Sự tồn tại đầy đủ của dữ liệu/model/báo cáo; (2) Độ khớp metric giữa mô hình lưu trữ `xgb_best_model.pkl` và `final_report.json`; (3) Độ chính xác của hàm suy diễn `predict_single()`; (4) Tính hợp lệ của dữ liệu Mining; (5) Cú pháp biên dịch của toàn bộ mã nguồn Streamlit.

## 3.7. Tổng kết chương

Chương 3 đã trình bày đầy đủ thiết kế kiến trúc hệ thống, quy trình tích hợp 5 bảng dữ liệu gốc thành 28,242 mẫu, các bước tiền xử lý, phương pháp thiết kế 44 đặc trưng, cấu hình thực nghiệm Apriori, K-Means, 6 mô hình hồi quy theo chia tách thời gian và thiết kế giao diện Web Streamlit. Các kết quả thực nghiệm chi tiết thu được từ quy trình này sẽ được trình bày và thảo luận ở Chương 4.

---

# CHƯƠNG 4. KẾT QUẢ VÀ THẢO LUẬN

## 4.1. Kết quả phân tích khám phá dữ liệu (EDA) và xu hướng thời gian

Phân tích EDA trên 28,242 quan sát (1990–2013) rút ra 4 phát hiện trọng tâm:

1. **Phân phối năng suất và hiệu quả của Log-transform:** Biến mục tiêu `hg/ha_yield` lệch phải rất mạnh (phần lớn dưới 100,000 hg/ha nhưng có giá trị lên tới ~500,000 hg/ha). Sau khi biến đổi `log1p`, phân phối trở nên gần chuẩn và đối xứng quanh đỉnh $\approx 10$ (~22,000 hg/ha), tạo điều kiện thuận lợi cho quá trình tối ưu hàm mất mát của các mô hình hồi quy.
2. **Phân hóa mạnh theo loại cây trồng và quốc gia:**
   - Nhóm cây lấy củ có năng suất vượt trội hoàn toàn so với ngũ cốc: *Potatoes* (~200,000 hg/ha) và *Cassava* (~150,000 hg/ha) cao gấp **10–13 lần** so với *Soybeans* hay *Sorghum* (<15,000 hg/ha).
   - Theo địa lý, các quốc gia nông nghiệp thâm canh cao (như UK, Belgium, Denmark đạt ~220,000–240,000 hg/ha) vượt trội so với một số quốc gia đang phát triển ở châu Phi/Nam Á (~33,000–35,000 hg/ha), tạo ra biên độ chênh lệch lên tới **30 lần**.
3. **Xu hướng tăng trưởng bền vững theo thời gian (1990–2013):**
   Năng suất trung bình toàn cầu tăng tuyến tính từ ~65,000 hg/ha (1990) lên ~90,000 hg/ha (2013). Phân tích hồi quy chuỗi thời gian theo từng loại cây trong `final_report.json` cho thấy toàn bộ 10 loại cây đều có xu hướng tăng dương:

| Loại cây trồng | Tốc độ tăng (`slope`, hg/ha/năm) | Hệ số $R^2$ xu thế | Nhận xét |
| :--- | :---: | :---: | :--- |
| **Cassava** | **+3,017.0** | 0.964 | Tăng trưởng nhanh nhất toàn bộ tập dữ liệu |
| **Potatoes** | **+2,746.9** | 0.978 | Xu hướng tuyến tính rất mạnh và ổn định |
| **Sweet potatoes** | +1,312.1 | 0.941 | Nhóm củ cải thiện năng suất rõ rệt |
| **Yams** | +1,003.0 | 0.889 | Tăng trưởng ổn định |
| **Maize** | +927.8 | **0.979** | Tăng trưởng đều đặn nhất trong nhóm ngũ cốc |
| **Rice, paddy** | +574.8 | 0.964 | Tăng trưởng ổn định |
| **Wheat** | +359.6 | 0.949 | Cải thiện từ từ |
| **Sorghum** | +262.4 | 0.833 | Tăng trưởng chậm |
| **Plantains and others** | +153.9 | 0.179 | Biến động mạnh theo năm |
| **Soybeans** | +120.4 | 0.829 | Tốc độ tăng thấp nhất |

4. **Tương quan biến gốc vs đặc trưng kỹ thuật:** Các biến gốc đơn lẻ chỉ đạt tương quan Pearson $0.00 - 0.09$ với `hg/ha_yield`. Sau khi thực hiện Feature Engineering, các đặc trưng mới như `is_high_yield_crop` ($r \approx 0.78$) và `yield_vs_crop_mean` ($r \approx 0.50$) giúp tăng mức độ tương quan lên **~8 lần**, khẳng định bước tạo đặc trưng là yếu tố then chốt quyết định hiệu năng mô hình.

## 4.2. Kết quả khai phá dữ liệu phi giám sát (Apriori & K-Means)

### 4.2.1. Kết quả Luật kết hợp Apriori

Với ngưỡng `min_support = 0.04` và `min_confidence = 0.45`, thuật toán Apriori trích xuất được tổng cộng **67 luật kết hợp**, trong đó có **9 luật dẫn tới Năng suất Cao (`yield_High`)** và **6 luật dẫn tới Năng suất Thấp (`yield_Low`)**. Một số luật tiêu biểu có độ nâng (Lift) và độ tin cậy cao nhất từ `outputs/reports/apriori_rules.json`:

| Tiền đề (Antecedents) | Hệ quả (Consequents) | Support | Confidence | Lift | Ý nghĩa nông nghiệp |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `{rain_Dry, yield_High}` | `{crop_Potatoes}` | 0.0565 | 58.65% | **3.87** | Vùng ít mưa đạt năng suất cao chủ yếu là trồng Khoai tây |
| `{temp_Cold, yield_High}` | `{crop_Potatoes}` | 0.0623 | 53.48% | **3.53** | Vùng khí hậu lạnh đạt năng suất cao gắn chặt với Khoai tây |
| `{pest_HighPest, crop_Potatoes}` | `{yield_High}` | 0.0425 | **100.00%** | **3.03** | Trồng Khoai tây kết hợp thâm canh bảo vệ thực vật cao chắc chắn cho năng suất cao |
| `{temp_Cold, crop_Potatoes}` | `{yield_High}` | 0.0623 | **98.10%** | **2.97** | Khoai tây ở vùng khí hậu ôn đới/lạnh cho xác suất năng suất cao 98.1% |
| `{pest_MedPest, crop_Potatoes}` | `{yield_High}` | 0.0542 | **97.89%** | **2.97** | Khoai tây với mức thuốc trừ sâu trung bình vẫn đạt năng suất cao 97.9% |
| `{rain_Dry, crop_Potatoes}` | `{yield_High}` | 0.0565 | **96.44%** | **2.92** | Khoai tây thích nghi tốt ở vùng có lượng mưa tương đối khô ráo |

### 4.2.2. Kết quả Phân cụm K-Means

Khảo sát $K \in [2, 10]$ cho thấy **Silhouette Score đạt đỉnh tại $K = 9$** với giá trị **0.3158**. Hồ sơ chi tiết 9 cụm từ `outputs/reports/cluster_summary.json` được tổng hợp như sau:

| Cụm | Số mẫu ($n$) | Năng suất TB (`hg/ha`) | Mưa TB (`mm`) | Nhiệt độ TB (`°C`) | Thuốc trừ sâu TB (`tấn`) | Cây trồng đại diện | Quốc gia tiêu biểu | Đặc trưng sinh thái |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **Cụm 0** | 307 | 72,655 | 1,987 | 23.71 | **110,419** | Potatoes, Maize, Rice paddy | Brazil, Colombia, Thailand | Năng suất trung bình, mưa cao |
| **Cụm 1** | 2,388 | 27,360 | **399** | 22.64 | 5,461 | Wheat, Sorghum, Maize | Burkina Faso, Mauritania, Zimbabwe | Khô, nóng, năng suất thấp |
| **Cụm 2** | 2,305 | 54,125 | 782 | **10.11** | 8,678 | Wheat, Maize, Soybeans | Bulgaria, Romania, Kazakhstan | Lạnh, mưa thấp |
| **Cụm 3** | 3,580 | 33,343 | 1,422 | 22.88 | 3,281 | Maize, Rice paddy, Sorghum | Burundi, Uganda, Rwanda | Nóng ẩm vừa, năng suất trung bình |
| **Cụm 4** | 943 | 153,003 | 1,996 | 25.58 | 4,691 | Potatoes, Cassava, Plantains | Jamaica, Nicaragua, Mauritius | Nhiệt đới mưa lớn, năng suất cao |
| **Cụm 5** | 594 | **307,495** | 981 | 12.12 | 24,668 | Potatoes, Sweet potatoes, Plantains | Japan, Australia, New Zealand | Năng suất cao nhất, khí hậu lạnh–ôn hòa |
| **Cụm 6** | 949 | 63,036 | 869 | 15.10 | 65,150 | Maize, Soybeans, Wheat | Italy, France, Argentina | Thâm canh thuốc trừ sâu cao |
| **Cụm 7** | 954 | 168,616 | 553 | 21.22 | 7,681 | Potatoes, Sweet potatoes, Cassava | Greece, Kenya, Mali | Khô hơn, nhiều cây lấy củ |
| **Cụm 8** | 1,110 | 42,716 | **2,631** | 25.29 | 11,047 | Maize, Rice paddy, Sweet potatoes | Ecuador, Colombia, Papua New Guinea | Nhiệt đới mưa rất lớn |

Kết quả phân cụm cho thấy Cụm 5 đạt năng suất trung bình cao nhất (**307,495 hg/ha**) và Cụm 1 có năng suất thấp nhất (**27,360 hg/ha**) trong khi điều kiện mưa và thuốc trừ sâu chênh lệch rất lớn giữa các cụm.

## 4.3. Kết quả huấn luyện và đánh giá mô hình dự báo

### 4.3.1. Đối chiếu hiệu năng 6 mô hình trên tập Test (2009–2013)

Bảng tổng hợp từ `outputs/reports/model_comparison.json` cho thấy sự chênh lệch rõ rệt giữa nhóm mô hình tuyến tính và nhóm mô hình Ensemble dạng cây trên 6,251 mẫu kiểm tra tương lai:

| Mô hình | $R^2$ (log) | MAE (`hg/ha`) | RMSE (`hg/ha`) | MAPE (%) | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest (200 trees)** | **0.9995** | **1,050.44** | 5,651.49 | **0.61%** | $R^2$ và MAE tốt nhất |
| **Gradient Boosting** | 0.9994 | 1,561.61 | 4,758.25 | 1.65% | Hiệu năng cân bằng cao |
| **XGBoost (Tuned)** | 0.9991 | 1,672.55 | **3,761.18** | 1.96% | **RMSE thấp nhất**, ổn định nhất |
| Linear Regression | 0.9448 | 19,724.49 | 185,428.60 | 21.20% | Baseline tuyến tính |
| Ridge ($\alpha = 10$) | 0.9439 | 19,646.02 | 191,461.11 | 21.44% | Hạn chế đa cộng tuyến |
| Lasso ($\alpha = 0.01$) | 0.8987 | 20,510.07 | 200,763.23 | 30.62% | Co cụm trọng số |

**Thảo luận lựa chọn mô hình chủ lực:** Mặc dù Random Forest đạt MAE thấp nhất (1,050 hg/ha), **XGBoost (Tuned)** được chọn làm mô hình triển khai chính thức vì: (1) Đạt **RMSE thấp nhất (3,761.18 hg/ha)** — giảm ~33% sai số lớn so với Random Forest (5,651.49 hg/ha), chứng tỏ khả năng kiểm soát các ca biến động mạnh tốt hơn; (2) Có dung lượng lưu trữ nhẹ (`~844 KB` cho `xgb_best_model.pkl`) và tốc độ suy diễn cực nhanh trên Web UI; (3) Đạt độ ổn định rất cao qua kiểm định chéo **5-Fold Cross-Validation với $R^2 = 0.9967 \pm 0.0021$**.

### 4.3.2. Đánh giá chi tiết XGBoost theo Loại cây, Dải sai số và Đặc trưng

1. **Hiệu năng theo từng loại cây (`final_report.json`):** Mô hình đạt $R^2 > 0.994$ đồng đều trên toàn bộ 10 loại cây trồng:
   - *Wheat*: $R^2 = 0.9985$, MAE = `546` hg/ha ($n=849$).
   - *Cassava*: $R^2 = 0.9983$, MAE = `4,160` hg/ha ($n=445$).
   - *Sweet potatoes*: $R^2 = 0.9981$, MAE = `2,740` hg/ha ($n=634$).
   - *Maize*: $R^2 = 0.9979$, MAE = `1,108` hg/ha ($n=913$).
   - *Yams*: $R^2 = 0.9978$, MAE = `1,724` hg/ha ($n=189$).
   - *Soybeans*: $R^2 = 0.9973$, MAE = `314` hg/ha ($n=719$).
   - *Rice, paddy*: $R^2 = 0.9971$, MAE = `727` hg/ha ($n=744$).
   - *Sorghum*: $R^2 = 0.9962$, MAE = `719` hg/ha ($n=685$).
   - *Plantains and others*: $R^2 = 0.9953$, MAE = `3,213` hg/ha ($n=124$).
   - *Potatoes*: $R^2 = 0.9949$, MAE = `3,590` hg/ha ($n=949$).
2. **Phân tích dải sai số (Error Bands):** Trong 6,251 mẫu kiểm tra, có **94.1%** số mẫu dự báo sai lệch trong phạm vi $\pm 5\%$, **99.1%** trong phạm vi $\pm 10\%$, **99.6%** trong $\pm 15\%$ và **99.9%** trong $\pm 30\%$.
3. **Tầm quan trọng của đặc trưng (`feature_importance.json`):** Top 5 đặc trưng đóng góp lớn nhất vào quyết định của XGBoost gồm:
   - `is_high_yield_crop`: **79.37%** (yếu tố phân tách thang đo giữa cây lấy củ và ngũ cốc).
   - `pest_crop_std`: **6.59%**.
   - `aver_crop_mean`: **3.35%**.
   - `yield_vs_crop_mean`: **2.72%**.
   - `pest_crop_mean`: **1.81%**.

## 4.4. Kết quả triển khai Web UI Streamlit và kiểm định tính nhất quán

Ứng dụng Web Streamlit (`app.py` cùng 5 trang trong `pages/`) đã được triển khai hoàn chỉnh và kiểm định thông qua `scripts/verify_consistency.py`. Kết quả kiểm định xác nhận **PASS 5/5 hạng mục**:
- Đầy đủ tệp dữ liệu xử lý, mô hình `xgb_best_model.pkl`, báo cáo JSON và các trang Streamlit không lỗi cú pháp.
- Tái tính toán từ `xgb_best_model.pkl` trên tập Test cho ra $R^2 = 0.999113$, $\text{MAE} = 1,672.55$, $\text{RMSE} = 3,761.18$, $\text{MAPE} = 1.96\%$ — **khớp chính xác 100%** với `outputs/reports/final_report.json`.
- Hàm suy diễn `predict_single()` của trang `5_🔮_Prediction.py` chuyển đổi đúng 44 đặc trưng đầu vào và chuẩn hóa theo `scaler_params.json`, cho phép người dùng thực nghiệm kịch bản mẫu (Potatoes–India, Maize–Brazil, Rice–Indonesia, Wheat–Canada) hoặc tự nhập thông số thời tiết để nhận kết quả theo `hg/ha`, `tạ/ha`, `tấn/ha` kèm đánh giá độ thích nghi FAO `grow_score` và cảnh báo stress khí hậu.

## 4.5. Thảo luận tổng hợp

Kết quả thực nghiệm chứng minh sự kết hợp giữa **Tri thức miền nông nghiệp (FAO `CROP_OPT`, cờ stress khí hậu, phân nhóm cây lấy củ)** và **Mô hình cây tăng cường độ dốc (XGBoost)** mang lại bước nhảy vọt về độ chính xác: giảm sai số MAE hơn **91%** (từ ~19,724 hg/ha ở Linear Regression xuống 1,673 hg/ha ở XGBoost) và giảm MAPE từ 21.20% xuống còn 1.96%. Song song đó, Apriori và K-Means đã bổ sung lớp tri thức giải thích trực quan về quy luật mùa vụ và phân vùng sinh thái, giúp hệ thống không chỉ dự báo chính xác con số mà còn hỗ trợ ra quyết định canh tác.

---

# CHƯƠNG 5. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN ĐỀ TÀI

## 5.1. Kết luận

Đề tài **"Dự báo Năng suất Cây trồng (Crop Yield Prediction)"** đã hoàn thành toàn diện 5 mục tiêu nghiên cứu đề ra ban đầu:
1. Tích hợp thành công 5 nguồn dữ liệu nông nghiệp – khí hậu quốc tế (FAO, World Bank, FAOSTAT) thành tập dữ liệu chuẩn hóa 28,242 dòng, 101 quốc gia, 10 loại cây trong giai đoạn 1990–2013.
2. Thực hiện phân tích EDA đa chiều và xây dựng bộ 44 đặc trưng kỹ thuật chuyên sâu, giúp nâng tương quan đặc trưng với năng suất từ mức $<0.09$ lên $0.78$.
3. Khai phá được 87 luật kết hợp Apriori có giá trị thực tiễn cao (độ tin cậy lên tới 100%, Lift 3.87) và phân hoạch thành công 9 cụm sinh thái canh tác bằng K-Means (Silhouette = 0.3158).
4. Đánh giá công bằng 6 mô hình hồi quy trên tập Test tương lai (2009–2013); lựa chọn **XGBoost (Tuned)** với $R^2 = 0.9991$, $\text{MAE} = 1,672.55\text{ hg/ha}$, $\text{RMSE} = 3,761.18\text{ hg/ha}$, $\text{MAPE} = 1.96\%$ và 99.1% dự báo nằm trong sai số $\pm 10\%$.
5. Xây dựng hoàn chỉnh hệ thống Web Dashboard đa trang bằng Streamlit, kiểm định tính nhất quán 100% giữa Pipeline Python và Web UI.

## 5.2. Những đóng góp của nghiên cứu

- **Về mặt khoa học dữ liệu:** Đề xuất bộ đặc trưng kết hợp giữa thống kê tổng hợp theo giống/quốc gia và chỉ số sinh thái FAO (`grow_score`, cờ stress nhiệt/hạn/úng/sương giá), khắc phục triệt để hạn chế phi tuyến của dữ liệu thời tiết thô.
- **Về mặt thực nghiệm:** Áp dụng chặt chẽ phương pháp chia tách dữ liệu theo thời gian (`<= 2008` và `> 2008`) cùng kiểm định chéo 5-Fold CV, đảm bảo độ tin cậy khách quan của kết quả dự báo.
- **Về mặt ứng dụng:** Đóng gói toàn bộ quy trình thành phần mềm Web UI trực quan, có khả năng tương tác lọc dữ liệu EDA, tra cứu luật Apriori, phân tích cụm K-Means và dự báo năng suất tức thời cho người dùng cuối.

## 5.3. Hạn chế của nghiên cứu

Bên cạnh các kết quả đạt được, đề tài vẫn còn một số hạn chế khách quan cần lưu ý:
1. **Độ phủ thời gian của dữ liệu gốc:** Bộ dữ liệu Kaggle chỉ cập nhật đến năm 2013, chưa phản ánh các biến động khí hậu cực đoan và tiến bộ công nghệ sinh học trong thập kỷ gần đây (2014–2026).
2. **Thiếu các biến thổ nhưỡng và quản lý vi mô:** Tập dữ liệu chưa bao gồm thông số chất lượng đất (độ pH, độ ẩm đất, hàm lượng đạm–lân–kali NPK), mật độ tưới tiêu, giống lai cụ thể hay các sự kiện thiên tai đột biến (bão, sâu bệnh dịch bùng phát).
3. **Phụ thuộc vào giả định mùa vụ khi dự báo tương lai:** Trong 44 đặc trưng, biến `yield_vs_crop_mean` (độ lệch năng suất tương đối so với trung bình giống cây) đóng góp ~2.72% tầm quan trọng; khi dự báo cho một năm hoàn toàn mới chưa thu hoạch, người dùng phải giả định mức độ thuận lợi mùa vụ (mặc định $0.0\sigma$ — điều kiện điển hình).
4. **Độ tách biệt cụm K-Means:** Silhouette Score đạt `0.3158` (mức trung bình) do các vùng khí hậu nông nghiệp trên thế giới có sự giao thoa tự nhiên liên tục chứ không tách rời hoàn toàn.

## 5.4. Hướng phát triển tiếp theo

Trong tương lai, nhóm đề xuất 4 hướng mở rộng để nâng cao giá trị thực tiễn của hệ thống:
1. **Cập nhật và làm giàu dữ liệu:** Thu thập bổ sung dữ liệu FAOSTAT giai đoạn 2014–2025, tích hợp dữ liệu thổ nhưỡng (SoilGrids) và chỉ số thực vật từ ảnh vệ tinh (NDVI/EVI) để thay thế sự phụ thuộc vào thống kê lịch sử.
2. **Giải thích mô hình cục bộ (Explainable AI — XAI):** Tích hợp thư viện **SHAP** hoặc **LIME** vào trang Prediction trên Streamlit để giải thích trực quan cho từng lần dự báo cụ thể (yếu tố nào đang làm tăng hoặc giảm năng suất của quốc gia đó).
3. **Mở rộng mô hình chuỗi thời gian và học sâu:** Thử nghiệm các kiến trúc chuyên biệt cho chuỗi thời gian bảng như **LightGBM**, **CatBoost** hoặc **Temporal Fusion Transformer (TFT)** để dự báo đa bước (multi-step forecasting) cho các năm tiếp theo.
4. **Triển khai đám mây (Cloud Deployment):** Đóng gói ứng dụng bằng **Docker** và triển khai lên **Streamlit Community Cloud** hoặc **Hugging Face Spaces** để người dùng có thể truy cập trực tuyến từ bất kỳ thiết bị nào.

---

# TÀI LIỆU THAM KHẢO

1. Agrawal, R., & Srikant, R. (1994). *Fast algorithms for mining association rules in large databases*. Proceedings of the 20th International Conference on Very Large Data Bases (VLDB), 487–499.
2. Breiman, L. (2001). *Random forests*. Machine Learning, 45(1), 5–32.
3. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.
4. Food and Agriculture Organization of the United Nations (FAO). *FAOSTAT Crops and Livestock Products Database & Crop Ecological Requirements*. https://www.fao.org/faostat/
5. Friedman, J. H. (2001). *Greedy function approximation: A gradient boosting machine*. Annals of Statistics, 29(5), 1189–1232.
6. Kaggle. *Crop Yield Prediction Dataset* (Patel, R., tổng hợp từ FAO & World Bank). https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset
7. MacQueen, J. (1967). *Some methods for classification and analysis of multivariate observations*. Proceedings of the 5th Berkeley Symposium on Mathematical Statistics and Probability, 1(14), 281–297.
8. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
9. Raschka, S. (2018). *MLxtend: Providing machine learning and data science utilities and extensions to Python's scientific computing stack*. Journal of Open Source Software, 3(24), 638.
10. Streamlit Inc. *Streamlit Documentation — Multi-page Apps & Caching*. https://docs.streamlit.io/

---

# TUYÊN BỐ SỬ DỤNG TRÍ TUỆ NHÂN TẠO

Trong quá trình thực hiện dự án, nhóm tác giả có sử dụng công cụ trí tuệ nhân tạo (AI) để hỗ trợ một số công việc gồm: gợi ý cấu trúc báo cáo, rà soát và chỉnh sửa nội dung trình bày, hỗ trợ phân tích mã nguồn, đề xuất phương án khắc phục lỗi kỹ thuật và chuẩn hóa tài liệu. Các kết quả, dữ liệu, quy trình phân tích và kết luận khoa học của dự án được nhóm thành viên tự kiểm tra, chạy thử, đối chiếu với tài liệu nguồn và chịu trách nhiệm hoàn toàn. Công cụ AI không thay thế quá trình thu thập dữ liệu, huấn luyện mô hình, đánh giá kết quả hoặc ra quyết định nghiên cứu của nhóm.

---

# PHỤ LỤC

## Phụ lục A. Cấu trúc thư mục mã nguồn dự án

```text
BTL_DATAMINING-main/
├── data/
│   ├── raw/                         # 5 file dữ liệu thô Kaggle
│   └── processed/                   # Dữ liệu sạch, 44 features, meta.json, scaler_params.json
├── outputs/
│   ├── models/                      # xgb_best_model.pkl
│   └── reports/                     # 5 file báo cáo JSON (final_report, model_comparison, ...)
├── pages/                           # 5 trang con của ứng dụng Streamlit
│   ├── 1_📊_EDA.py
│   ├── 2_⛏️_Data_Mining.py
│   ├── 3_⚙️_Preprocessing_FeatureEngineering.py
│   ├── 4_📈_Model_Evaluation.py
│   └── 5_🔮_Prediction.py
├── scripts/
│   ├── run_pipeline.py              # Chạy tự động toàn bộ 6 bước pipeline
│   └── verify_consistency.py        # Kiểm định tính nhất quán giữa Pipeline và Web UI
├── src/                             # Các mô-đun Python tái sử dụng (loader, engineering, miner, trainer, evaluator, ui_helpers)
├── app.py                           # Trang chủ & Dashboard Streamlit
├── run_app.bat / run_app.ps1        # Kịch bản khởi chạy nhanh Web UI trên Windows
├── requirements.txt                 # Danh sách thư viện phụ thuộc
└── report.md                        # Báo cáo nghiên cứu đầy đủ 5 chương
```

## Phụ lục B. Hướng dẫn chạy Pipeline, Kiểm định và Khởi động Demo

```bash
# 1. Kích hoạt môi trường ảo và cài đặt thư viện
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Chạy toàn bộ pipeline 6 bước (tùy chọn nếu cần tái tạo outputs/)
python scripts/run_pipeline.py --step all

# 3. Kiểm định tính nhất quán giữa Pipeline và Streamlit
python scripts/verify_consistency.py

# 4. Khởi động ứng dụng Web UI Streamlit tại http://localhost:8501
streamlit run app.py
```
