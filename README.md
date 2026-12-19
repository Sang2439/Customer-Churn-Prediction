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

## Hướng dẫn chạy phần 3 — Phân cụm và khai phá hành vi

Phần này hướng dẫn tạo kết quả phân cụm, luật kết hợp và sử dụng chúng cho mô hình
dự đoán churn, dashboard. Chạy các lệnh từ thư mục gốc dự án.

### 1. Chuẩn bị môi trường và dữ liệu

Kích hoạt môi trường đã tạo ở phần trước và cài thêm thư viện:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
python -m pip install -r reports/dependencies-tv3.txt
```

Trên Linux/macOS, dùng `source .venv/bin/activate` để kích hoạt môi trường.

Đầu vào cần có:

- `data/processed/transactions.parquet`: giao dịch mua hợp lệ để tạo giỏ hàng.
- `data/features/customer_snapshot.parquet`: đặc trưng theo khách hàng và tháng.
- `data/features/train.parquet`, `val.parquet`, `test.parquet`: các tập theo thời gian.

Nếu chưa có `data/features/`, chạy lại bước tạo đặc trưng đã hướng dẫn ở phần trước:

```powershell
python -m src.data.feature_engineering
```

Lệnh này cần cả `transactions.parquet` và `returns.parquet` trong `data/processed/`.

### 2. Chạy phân tích và tạo kết quả

```powershell
python -m src.mining.run_behavior_mining
```

Pipeline thử K-Means với k=2–8 trên RFM sau `log1p` và chuẩn hóa, chọn k theo
Silhouette trên train, rồi gán cụm cho các snapshot còn lại. FP-Growth khai phá
giỏ hàng theo hóa đơn với support ≥0,01, confidence ≥0,30, lift >1 và tối đa ba sản phẩm.

| File đầu ra | Cách sử dụng cho phần tiếp theo |
| --- | --- |
| `outputs/customer_segments.csv` | Ghép phân khúc vào dữ liệu khách hàng bằng `customer_id` + `snapshot_date` |
| `outputs/cluster_profiles.csv` | Hiển thị hồ sơ RFM trên thang gốc và churn theo cụm, tách theo `split` |
| `outputs/cluster_scores.csv` | Bảng điểm k=2–8 để giải thích lựa chọn số cụm |
| `outputs/association_rules.csv` | Hiển thị luật mua cùng, tên sản phẩm, support/confidence/lift |
| `outputs/frequent_itemsets.csv` | Tra cứu các tập sản phẩm phổ biến |
| `models/clustering_pipeline.joblib` | Gán cụm bằng pipeline log transform, scaler và K-Means đã fit trên train |
| `models/clustering_pca.joblib` | Chiếu dữ liệu đã qua preprocessing lên PCA để minh họa |
| [reports/behavior_mining.md](reports/behavior_mining.md) | Phương pháp, kết quả, insight và giới hạn |

Các CSV kết quả phần 3 và hai mô hình phân cụm được cho phép lưu trên Git bằng
ngoại lệ cụ thể trong `.gitignore`. Thành viên có thể dùng bộ file đã chia sẻ,
hoặc chạy pipeline để tạo lại. Các quy tắc Git của dữ liệu đầu vào vẫn giữ nguyên.
Để nạp mô hình đã lưu, dùng Python 3.13 và các phiên bản thư viện được ghi tại
`reports/mining-environment-lock.txt`:

```powershell
python -m pip install -r reports/mining-environment-lock.txt
```

Pipeline tổng cũng chạy kiểm tra độ ổn định qua năm seed, đánh giá luật theo thời gian
và độ nhạy ngưỡng. Có thể chạy riêng phần bổ sung bằng:

```powershell
python -m src.mining.robustness
python -m src.mining.run_behavior_mining --report-only
```

| Kết quả bổ sung trong `outputs/` | Nội dung |
| --- | --- |
| `cluster_stability_scores.csv`, `cluster_stability_runs.csv`, `cluster_stability_summary.csv` | Điểm từng seed/k, k được chọn và ARI so với mô hình chính |
| `association_rules_temporal.csv` | Luật học trước 01/06/2011 và chỉ số được tính lại sau mốc này, kể cả luật không còn xuất hiện |
| `association_threshold_sensitivity.csv` | So sánh ngưỡng support/confidence trên giai đoạn đầu |
| `rule_application_examples.csv` | Năm tập sản phẩm tiêu biểu, hành động và chỉ tiêu đánh giá |
| `segment_actions.csv` | Hành động và KPI cho từng cụm |

Kết luận và giới hạn được trình bày tại mục 10 của báo cáo. Ví dụ ứng dụng được
chọn theo chỉ số giai đoạn đầu, không chọn dựa vào mức thành công ở giai đoạn sau.

### 3. Đọc phân khúc cho mô hình dự đoán churn

```python
import pandas as pd

train_df = pd.read_parquet("data/features/train.parquet")
segments = pd.read_csv(
    "outputs/customer_segments.csv",
    dtype={"customer_id": "string"},
    parse_dates=["snapshot_date"],
)
keys = ["customer_id", "snapshot_date"]
train_segments = segments.loc[segments["split"].eq("train"), keys + ["cluster"]]
train_with_cluster = train_df.merge(
    train_segments, on=keys, how="left", validate="one_to_one"
)
assert train_with_cluster["cluster"].notna().all()
```

Thực hiện tương tự với `val` và `test`, lọc đúng `split`. Nếu thử dùng `cluster`
làm đặc trưng bổ sung, xem đây là biến phân loại và so sánh với mô hình không có
phân khúc. Chọn cấu hình trên validation, chỉ đánh giá test sau khi đã chốt.
Không đưa ID, ngày snapshot hoặc nhãn churn vào feature mặc định.
Không fit lại scaler/K-Means trên validation, test hoặc toàn bộ snapshot.

### 4. Đọc dữ liệu cho dashboard

Để đếm khách ở một thời điểm, lọc một `snapshot_date` thay vì cộng tất cả các tháng:

```python
current = segments.loc[
    segments["snapshot_date"].eq(segments["snapshot_date"].max())
].copy()
cluster_counts = current.groupby("cluster").size()

import json
rules = pd.read_csv("outputs/association_rules.csv")
for column in ["antecedents", "consequents", "antecedent_names", "consequent_names"]:
    rules[column] = rules[column].map(json.loads)
```

`segments` được đọc ở ví dụ trên. Mốc cuối có nhãn churn trống vì thiếu dữ liệu
tương lai; không hiển thị churn thực tế bằng 0. Mã cụm chỉ là định danh, không có
thứ tự tốt/xấu. Các vế của luật là tập sản phẩm; với vế trái nhiều mã, giỏ phải
chứa đủ các mã đó. Luật toàn kỳ phục vụ mô tả, chưa phải đánh giá gợi ý trên tương lai.

Nếu cần gán cụm cho dữ liệu mới có cùng định nghĩa RFM, dùng mô hình đã lưu:

```python
import joblib
from src.mining.clustering import RFM_COLUMNS

pipeline = joblib.load("models/clustering_pipeline.joblib")
predicted_clusters = pipeline.predict(current[RFM_COLUMNS])
```

### 5. Notebook và kiểm tra kết quả

Hai notebook phân tích là [03_clustering.ipynb](notebooks/03_clustering.ipynb) và
[04_association_rules.ipynb](notebooks/04_association_rules.ipynb). Để tạo lại,
thực thi notebook và kiểm tra toàn bộ kết quả:

```powershell
python -m src.mining.build_notebooks --execute
python -m pytest tests/test_behavior_mining.py tests/test_feature_engineering.py -v --junitxml=reports/test_results_tv3.xml
python -m src.mining.verify_delivery
python -m src.mining.run_behavior_mining --report-only
```

`verify_delivery` kiểm tra dữ liệu xuất, mô hình, notebook đã chạy và log kiểm thử.
Kết quả lưu trong `reports/delivery_validation_tv3.json`.

## TV5 — Dashboard Streamlit & tích hợp

Dashboard đọc các kết quả đã xuất của TV1–TV4 trong `outputs/`, `reports/` và `models/`; **không huấn luyện lại** mô hình trong ứng dụng. Điểm dự đoán cho snapshot cuối được lấy từ `outputs/predictions_latest.csv`, hoặc tự suy luận bằng `models/best_model.joblib` nếu file này chưa có.

### Chạy demo

Dùng Python 3.12, chạy từ thư mục gốc dự án.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Nếu muốn tạo lại điểm dự đoán snapshot cuối (tùy chọn, ~15 giây):

```bash
python -m src.data.feature_engineering
python -m src.models.predict --input data/features/customer_snapshot.parquet --latest --output outputs/predictions_latest.csv
```

### Bốn trang

| Trang | Nội dung | Nguồn |
| --- | --- | --- |
| Overview | KPI theo snapshot, khách hoạt động và churn theo tháng, EDA | `customer_segments.csv`, `predictions*.csv`, `reports/eda_tables.json` |
| Segmentation | Hồ sơ cụm RFM, PCA, churn theo cụm, lý do chọn k | `customer_segments.csv`, `cluster_*.csv` |
| Behavior Mining | Bảng luật có bộ lọc, gợi ý bán kèm theo giỏ, độ ổn định theo thời gian | `association_rules*.csv`, `rule_application_examples.csv` |
| Prediction & Insights | Chọn khách + snapshot: xác suất churn, thứ hạng, giải thích TreeSHAP, danh sách ưu tiên, độ tin cậy mô hình, hành động theo cụm | `predictions*.csv`, `model_metrics.csv`, `feature_importance.csv`, `segment_actions.csv` |

### Data contract tích hợp

- Khóa ghép duy nhất: `customer_id` (chuỗi) + `snapshot_date`. Ghép `customer_segments.csv` với điểm dự đoán bằng `validate="one_to_one"`; sai khóa hoặc thiếu cột thì app báo lỗi tiếng Việt, không văng traceback.
- Danh sách file, owner và cột bắt buộc nằm ở `ARTIFACTS` trong `app/common.py`.
- Snapshot `2011-12-01` chưa đủ 30 ngày tương lai nên `churn` trống: app hiển thị "Chưa có nhãn", không bao giờ hiển thị 0%.
- Điểm dự đoán chỉ có cho 3 tháng test (09–11/2011) và snapshot cuối; điểm trên train/val là in-sample nên không hiển thị.
- Mã cụm chỉ là định danh, không có thứ tự tốt/xấu. Mức ưu tiên (cao/trung bình/theo dõi) là quy tắc theo thứ hạng trong tháng của dashboard, chưa được kiểm chứng.

### Kiểm thử end-to-end

```bash
python -m pytest tests/test_dashboard.py -v
```

Bộ test kiểm tra: mọi trang chạy không lỗi, khóa ghép khớp, snapshot cuối không có nhãn, AP/ROC-AUC tính lại từ điểm đã ghép khớp `model_metrics.csv`, giải thích SHAP nhất quán với điểm, và app xử lý được khi thiếu artifact. Các thư viện cần để chạy bộ kiểm thử đã có trong `requirements.txt`.

### Giới hạn

Churn là "không mua lại trong 30 ngày", không phải rời bỏ vĩnh viễn. Lợi thế xếp hạng của mô hình là khiêm tốn (top 10% điểm cao nhất chứa 13,7% số ca churn trên test, tỷ lệ nền 61,2%). Phân tích cohort chưa được triển khai ở các phần trước nên dashboard không có biểu đồ cohort.

## XGBoost: SHAP và học liên tục theo tháng

**Kết quả trên 6.518 lượt khách có nhãn, tháng 9–11/2011.** Một khách có thể xuất hiện ở nhiều mốc. Các chỉ số tính trên toàn bộ dự đoán đã lưu, không lấy trung bình các tháng.

| Chiến lược | F1 | Precision | Recall | ROC-AUC | AP | Báo nhầm | Bỏ sót |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 0,7856 | 0,6597 | 0,9709 | 0,7324 | 0,7850 | 1.997 | 116 |
| Incremental | 0,7882 | 0,6647 | 0,9679 | 0,7343 | 0,7874 | 1.947 | 128 |
| Incremental + Replay | 0,7867 | 0,6627 | 0,9677 | 0,7329 | 0,7842 | 1.964 | 129 |

Incremental giảm 50 báo nhầm nhưng bỏ sót thêm 12 lượt so với Static. Replay chưa cải thiện so với Incremental ở cả năm chỉ số. Tháng 9 cả ba cùng F1 0,7960. Từ tháng 10 sang 11, F1 giảm từ 0,8085 xuống 0,7564 (Static), 0,8109 xuống 0,7610 (Incremental) và 0,8092 xuống 0,7586 (Replay). Tỷ lệ churn cùng kỳ giảm từ 64,8% xuống 57,1%. Chỉ có hai tháng có nhãn sau cập nhật, chưa đủ để kết luận về độ ổn định lâu dài hay khả năng chống quên.

![Hiệu suất theo tháng](reports/figures/replay_metrics.png)

### Tái lập từ thư mục gốc (PowerShell, Python 3.12)

Dùng dữ liệu TV1 trong `data/processed/` và pipeline TV4 đã lưu tại `models/best_model.joblib`. Không cần huấn luyện lại các mô hình phân loại.

```powershell
py -3.12 -m venv .venv-replay
.\.venv-replay\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m src.data.feature_engineering --report data/features/replay_features.json
python -m src.models.replay
python -m pytest -q
python -m streamlit run app/streamlit_app.py
```

Ở trang **Dự đoán churn & gợi ý ưu tiên**, mở **SHAP & học liên tục** để xem bảng và biểu đồ. Trong **Theo khách hàng**, chọn ngày, khách và bật Waterfall. Điểm và Waterfall cá nhân dùng mô hình TV4 gốc. Streamlit chỉ đọc kết quả và tính giải thích, không huấn luyện.

### Dữ liệu và thời điểm cập nhật

TV2 tính 11 đặc trưng từ lịch sử trước T, với cửa sổ mua hàng chính [T−90 ngày, T). Churn = 1 nếu không có giao dịch mua hợp lệ trong [T, T+30 ngày). Không đủ 30 ngày thì nhãn để trống. TV4 dùng 30.935 dòng train đến 01/05/2011 và 5.942 dòng validation tháng 6–8 để chọn cấu hình và ngưỡng. Ba bản sao XGBoost bắt đầu với 80 cây, giữ nguyên ngưỡng 0,37475014 và bộ điền trung vị kèm cờ thiếu đã fit trên train. Dummy, Logistic Regression và Random Forest không tham gia cập nhật.

1. Trước mỗi mốc, chấm các dự đoán cũ đã đủ 30 ngày bằng nhãn vừa khả dụng, sau đó mới cập nhật. Ví dụ ngày 01/10 dùng nhãn 01/09, rồi dự đoán tháng 10. Không dùng nhãn tháng 10 trước 31/10.
2. Static giữ nguyên. Incremental học batch mới đủ nhãn; Replay thêm 512 dòng lấy không hoàn lại từ bộ nhớ tối đa 4.096 dòng (seed 42), khởi tạo từ train. Sau cập nhật mới trộn batch vào bộ nhớ và lấy mẫu giới hạn lại. Hai nhánh dùng `xgb_model` thêm 5 cây mỗi lần, không phải `partial_fit`. Sau ba lần cập nhật có 95 cây.
3. Tại T, lưu xác suất, quyết định và SHAP trước khi học batch T. Dữ liệu kết thúc 09/12/2011 nên 2.833 lượt ngày 01/12 chỉ có dự đoán và SHAP, chưa được chấm hoặc dùng để học. Cửa sổ này kết thúc trước 31/12, không dự báo tháng 1. Khi có giao dịch mới, cập nhật dữ liệu TV1 rồi chạy lại TV2 và replay từ mô hình gốc, giữ nguyên các mốc chia. Đây là mô phỏng lịch sử, không tự sinh tháng thiếu.

### Đọc SHAP

[Bar](reports/figures/replay_bar.png) và [Beeswarm](reports/figures/replay_beeswarm.png) dùng Static trên các lượt có nhãn. TreeExplainer tính trên đầu vào đã xử lý; cộng đóng góp của cờ thiếu vào biến gốc trước khi lấy trị tuyệt đối. Kiểm tra giá trị nền cộng tổng SHAP khớp đầu ra log-odds cho từng dòng. Khoảng cách mua trung bình dài thường đẩy điểm lên; tần suất mua cao và thời gian làm khách dài thường kéo điểm xuống. Độ phân tán cho thấy tác động khác nhau giữa các khách.

[Waterfall khách 12347, 01/09](reports/figures/replay_waterfall.png): từ nền 0,811 log-odds, tuổi khách −0,26, chi tiêu −0,20, recency −0,16 và khoảng cách mua +0,12 cùng các biến khác đưa đầu ra về 0,297. Sigmoid cho xác suất 57,37%, vượt ngưỡng dù thấp hơn mức nền.

![Mean absolute SHAP theo tháng](reports/figures/replay_shap_time.png)

Ở Incremental, từ tháng 9 đến tháng 12, mean |SHAP| của avg_purchase_gap tăng 0,564 → 0,636, unique_products tăng 0,029 → 0,078, customer_age giảm 0,226 → 0,204. Ngay cả Static có avg_purchase_gap tăng lên 0,612. Thành phần khách thay đổi cũng làm SHAP thay đổi; chưa thể kết luận concept drift hay quan hệ nhân quả.

### Tệp bàn giao và kiểm thử

- Mới: `src/models/replay.py`, `src/models/replay_plots.py`, `tests/test_replay.py`.
- Sửa: `app/pages/churn_prediction.py`, `app/pages/insights.py`, `requirements.txt`, `.gitignore`, `README.md`.
- Mô hình: `models/replay_incremental.joblib`, `models/replay_experience.joblib`.
- Dữ liệu: TV2 tái tạo bốn Parquet nêu trên và `data/features/replay_features.json`. Kết quả trong `outputs/`: [dự đoán](outputs/replay_predictions.csv), [theo tháng](outputs/replay_monthly.csv), [tổng hợp](outputs/replay_summary.csv), [SHAP](outputs/replay_shap.csv), [nhật ký cập nhật](outputs/replay_updates.csv). Năm ảnh trong `reports/figures/` được liên kết ở trên.
- Kiểm thử với Python 3.12.10 và pandas 2.3.3: 91/91 đạt, không bỏ qua ca nào. Bộ kiểm thử bao gồm đếm sản phẩm phân biệt trong giỏ, đối chiếu xác suất Static với TV4 và bật Waterfall sau khi mô phỏng thiếu dữ liệu.
