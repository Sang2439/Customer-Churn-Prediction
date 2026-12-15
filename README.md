# Customer Churn & Behavior Mining

Dự án khai phá dữ liệu hành vi khách hàng (Customer Behavior Mining) và dự đoán rời bỏ (Customer Churn Prediction), kết hợp các kỹ thuật phân khúc khách hàng, luật kết hợp, phân tích cohort, học máy và trực quan hóa tương tác qua Streamlit.

## 📁 Cấu trúc dự án
## Cấu trúc dự án tham khảo AI có thể góp ý để sửa.

```text
customer-churn-behavior-mining/
│
├── data/                           # Lưu trữ dữ liệu qua các giai đoạn xử lý
│   ├── raw/                        # Dữ liệu gốc ban đầu (chưa qua chỉnh sửa)
│   ├── processed/                  # Dữ liệu đã được làm sạch và chuẩn hóa
│   └── features/                   # Dữ liệu chứa các đặc trưng đã trích xuất (RFM, hành vi,...)
│
├── notebooks/                      # Jupyter Notebooks phục vụ khám phá và thử nghiệm
│   ├── 01_eda.ipynb                # Khám phá dữ liệu ban đầu (Exploratory Data Analysis)
│   ├── 02_feature_engineering.ipynb# Thử nghiệm tạo và lựa chọn đặc trưng
│   ├── 03_rfm_analysis.ipynb       # Phân tích giá trị khách hàng theo mô hình RFM
│   ├── 04_clustering.ipynb         # Thử nghiệm phân cụm khách hàng (K-Means, DBSCAN, GMM,...)
│   ├── 05_association_rules.ipynb  # Khai phá luật kết hợp hành vi/sản phẩm (Apriori, FP-Growth)
│   ├── 06_cohort_analysis.ipynb    # Phân tích tỷ lệ giữ chân khách hàng theo nhóm thời gian
│   ├── 05_churn_prediction.ipynb   # TV4 — So sánh mô hình và kiểm tra dự đoán churn
│   └── 08_model_explainability.ipynb # Giải thích mô hình học máy (SHAP, Feature Importance)
│
├── src/                            # Mã nguồn chính của dự án (dạng module hóa)
│   ├── data/                       # Xử lý và biến đổi dữ liệu
│   │   ├── preprocessing.py        # Làm sạch, xử lý giá trị thiếu, ngoại lai và mã hóa dữ liệu
│   │   └── feature_engineering.py  # Pipeline trích xuất đặc trưng phục vụ huấn luyện
│   │
│   ├── mining/                     # Các thuật toán khai phá dữ liệu hành vi
│   │   ├── rfm.py                  # Tính toán chỉ số Recency, Frequency, Monetary & phân hạng
│   │   ├── clustering.py           # Phân nhóm khách hàng theo đặc trưng hành vi
│   │   ├── association_rules.py    # Khai phá mẫu phổ biến và luật kết hợp
│   │   └── cohort.py               # Tính toán ma trận giữ chân khách hàng (Retention Matrix)
│   │
│   ├── models/                     # Quy trình xây dựng và vận hành mô hình dự đoán
│   │   ├── churn_labeling.py       # Định nghĩa quy tắc và gán nhãn khách hàng rời bỏ (Churn)
│   │   ├── train.py                # Huấn luyện và tối ưu tham số mô hình
│   │   ├── evaluate.py             # Đánh giá hiệu năng mô hình (ROC-AUC, F1, Precision/Recall)
│   │   └── predict.py              # Dự đoán xác suất rời bỏ trên tập dữ liệu mới
│   │
│   └── utils/                      # Các hàm tiện ích dùng chung (đọc/ghi file, logging, config)
│
├── app/                            # Ứng dụng web trực quan hóa kết quả bằng Streamlit
│   ├── streamlit_app.py            # Điểm khởi chạy chính của ứng dụng Streamlit
│   └── pages/                      # Các trang chức năng trên giao diện Dashboard
│       ├── overview.py             # Tổng quan chỉ số kinh doanh và tỷ lệ rời bỏ
│       ├── segmentation.py         # Trực quan hóa phân khúc RFM và các cụm khách hàng
│       ├── behavior_mining.py      # Hiển thị luật kết hợp và biểu đồ Cohort
│       ├── churn_prediction.py     # Công cụ dự đoán churn theo thời gian thực / theo lô
│       └── insights.py             # Tổng hợp đề xuất chiến lược giữ chân khách hàng
│
├── models/                         # Lưu trữ các trọng số/mô hình đã huấn luyện (.pkl, .joblib)
├── reports/                        # Lưu biểu đồ xuất ra, báo cáo đánh giá và tài liệu phân tích
├── tests/                          # Unit tests kiểm thử tính đúng đắn của các module trong src/
├── configs/                        # File cấu hình tham số dự án (.yaml, .json)
│
├── requirements.txt                # Danh sách các thư viện Python cần thiết
├── .gitignore                      # Danh sách file/thư mục bỏ qua khi đẩy lên Git
└── README.md                       # Tài liệu tổng quan và hướng dẫn sử dụng dự án
```

## 🚀 Hướng dẫn chạy nhanh — TV2 (Tạo các file Parquet đặc trưng & chia tập)

Các file trong `data/features/*.parquet` không được đẩy lên Git theo `.gitignore`, nhưng dữ liệu sạch đầu vào (`data/processed/transactions.parquet`, `data/processed/returns.parquet`) đã có sẵn trong repo. Các thành viên (TV3, TV4, TV5) có thể tái tạo toàn bộ 4 file Parquet đặc trưng trong ~5 giây như sau:

### 1. Cài đặt môi trường (từ thư mục gốc dự án)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r reports/dependencies-tv2.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r reports/dependencies-tv2.txt
```

### 2. Chạy pipeline sinh các file Parquet (`data/features/`)
```bash
python -m src.data.feature_engineering
```
Lệnh trên sẽ đọc và kiểm tra schema dữ liệu sạch từ `data/processed/`, sau đó xuất 4 file Parquet đúng Data Contract 14 cột vào `data/features/`:
- `data/features/customer_snapshot.parquet` (46,228 dòng · 22 mốc `2010-03-01` → `2011-12-01`, gồm mốc hiện tại `2011-12-01` có `churn = <NA>`)
- `data/features/train.parquet` (30,935 dòng · `2010-03-01` → `2011-05-01`)
- `data/features/val.parquet` (5,942 dòng · `2011-06-01` → `2011-08-01`)
- `data/features/test.parquet` (6,518 dòng · `2011-09-01` → `2011-11-01`)

### 3. Chạy kiểm thử đơn vị & chống Data Leakage (tùy chọn)
```bash
python -m pytest tests/test_feature_engineering.py -v
```

### 4. Cách đọc dữ liệu Parquet trong code (TV3 / TV4 / TV5)
```python
import pandas as pd
from src.data.feature_engineering import FEATURE_COLUMNS, validate_feature_frame

# Dành cho TV4 (Huấn luyện & đánh giá mô hình)
train_df = pd.read_parquet("data/features/train.parquet")
val_df = pd.read_parquet("data/features/val.parquet")
test_df = pd.read_parquet("data/features/test.parquet")

X_train, y_train = train_df[FEATURE_COLUMNS], train_df["churn"]

# Dành cho TV3 (Phân cụm) & TV5 (Dashboard)
snapshots = pd.read_parquet("data/features/customer_snapshot.parquet")
validate_feature_frame(snapshots, require_labels=False)
```

Chi tiết đầy đủ về định nghĩa 14 cột, cửa sổ 90/30 ngày, phân tích độ nhạy horizon và hướng dẫn bàn giao xem tại [`reports/feature_dictionary.md`](reports/feature_dictionary.md) và [`notebooks/02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb).

## TV4 — Huấn luyện và dự đoán churn

Với Python 3.12 và ba tập Parquet do TV2 tạo, chạy từ thư mục gốc của dự án.

```bash
python -m pip install -r requirements.txt
python -m src.models.train
python -m src.models.predict --input data/features/customer_snapshot.parquet --latest --output outputs/latest.csv
```

Xem [báo cáo đánh giá và cách nạp pipeline](reports/model_evaluation.md) cùng [notebook thực nghiệm](notebooks/05_churn_prediction.ipynb). Lệnh dự đoán dùng ngưỡng đã chọn trên validation.
