# Từ điển Đặc trưng, Định nghĩa Nhãn Churn & Chiến lược Chia Tập Thời gian — TV2

**Đề tài:** Customer Churn Prediction & Customer Behavior Mining  
**Module:** Thành viên 2 — Feature Engineer (`FE-01` – `FE-05`)  
**Dữ liệu đầu vào (bàn giao TV1):**
- `data/processed/transactions.parquet`: 776,596 dòng giao dịch mua hợp lệ (`2009-12-01 07:45:00` → `2011-12-09 12:50:00`).
- `data/processed/returns.parquet`: 22,497 dòng sự kiện hủy/trả hàng (19,104 dòng tiền tố `C/c`, trong đó 18,390 dòng có `customer_id`, tương ứng 7,901 hóa đơn hủy duy nhất).

Mọi số liệu thống kê trong tài liệu này được tính trực tiếp từ dữ liệu thật qua pipeline tái tạo được (`python -m src.data.feature_engineering`) và lưu đối chiếu tại `reports/feature_summary.json`.

---

## 1. Thiết kế Snapshot & Định nghĩa Nhãn Churn (90/30)

### 1.1. Mốc Snapshot hàng tháng ($T$)
- Tạo snapshot định kỳ vào **ngày đầu mỗi tháng** (`MS`, thời điểm `00:00:00`) từ mốc đầu tiên có đủ **90 ngày lịch sử** đến mốc tháng cuối cùng trong dữ liệu:
  - Dữ liệu bắt đầu `2009-12-01 07:45:00` → mốc đầu tiên có đủ 90 ngày lịch (`Dec 2009 + Jan 2010 + Feb 2010`) là **`2010-03-01`**.
  - Dữ liệu kết thúc `2011-12-09 12:50:00` → mốc cuối cùng là **`2011-12-01`**.
  - Tổng cộng **22 mốc snapshot hàng tháng**, cho **46,228 dòng** `(customer_id, snapshot_date)` thuộc **5,824 khách hàng duy nhất**.
- **Điều kiện đưa khách hàng vào snapshot $T$:** chỉ giữ khách hàng có **ít nhất 1 giao dịch mua hợp lệ** trong cửa sổ quan sát 90 ngày `[T - 90 ngày, T)`.

### 1.2. Cửa sổ quan sát & Cửa sổ nhãn (Nửa mở, Chống Leakage)
| Cửa sổ | Khoảng thời gian | Mục đích | Quy tắc chặt |
| :--- | :--- | :--- | :--- |
| **Quan sát chính (Lookback)** | `[T - 90 ngày, T)` | Chọn tập khách hoạt động & tính RFM + hành vi 90 ngày | Chỉ dùng dữ liệu **strictly `< T`** (`invoice_date < T`) |
| **Lịch sử trước $T$** | `(-∞, T)` | Tính `customer_age` và `avg_purchase_gap` | Chỉ dùng dữ liệu **strictly `< T`**; tuyệt đối không dùng thống kê toàn kỳ |
| **Ngắn hạn (Short window)** | `[T - 30 ngày, T)` | Tính `orders_last_30_days`, `spending_last_30_days` | Chỉ dùng dữ liệu **strictly `< T`** |
| **Cửa sổ nhãn (Horizon)** | `[T, T + 30 ngày)` | Gán nhãn `churn` | Chỉ dùng `transactions.parquet` (mua hợp lệ); **không** tính `returns.parquet` là lượt mua mới |

### 1.3. Quy tắc gán nhãn `churn`
- Nếu $T + 30\text{ ngày} \le \max(\text{invoice\_date})$ (`2011-12-09 12:50:00`):
  - `churn = 0` nếu khách hàng có $\ge 1$ giao dịch mua hợp lệ trong `[T, T + 30 ngày)`.
  - `churn = 1` nếu khách hàng **không** có giao dịch mua hợp lệ nào trong `[T, T + 30 ngày)`.
- Nếu $T + 30\text{ ngày} > \max(\text{invoice\_date})$ (cửa sổ tương lai chưa đủ 30 ngày — cụ thể là mốc **`2011-12-01`**, gồm 2,833 khách hàng):
  - `churn = <NA>` (kiểu nullable `Int64`).
  - Được **giữ trong `customer_snapshot.parquet`** để TV3/TV4/TV5 phân cụm và dự đoán hiện tại, và **loại hoàn toàn khỏi `train / val / test`**.

---

## 2. Từ điển Đặc trưng (Data Contract — 14 cột bắt buộc)

Cả 4 file đầu ra (`customer_snapshot.parquet`, `train.parquet`, `val.parquet`, `test.parquet`) đều tuân thủ chính xác thứ tự 14 cột, định dạng `snake_case`, và kiểu dữ liệu sau:

| # | Tên cột | Kiểu dữ liệu | Vai trò | Định nghĩa & Công thức chính xác (dữ liệu `< T`) | Miền giá trị & Missing |
| :---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `customer_id` | `string` (Arrow string) | Khóa ghép | Mã khách hàng định danh chuẩn hóa từ TV1 | Non-null; kết hợp cùng `snapshot_date` là khóa duy nhất |
| 2 | `snapshot_date` | `datetime64[ns]` | Khóa ghép | Mốc thời gian dự đoán $T$ (ngày 01 hàng tháng, `00:00:00`) | Non-null; `2010-03-01` → `2011-12-01` |
| 3 | `recency` | `float64` | RFM | Số ngày từ lần mua hợp lệ gần nhất trước $T$ đến $T$: `(T - max(invoice_date)) / 86400s` | `(0, 90.0]`; 0% missing |
| 4 | `frequency` | `int64` | RFM | Số hóa đơn mua hợp lệ (`nunique(invoice_id)`) trong `[T - 90d, T)` *(không đếm số dòng mặt hàng)* | $\ge 1$; 0% missing |
| 5 | `monetary` | `float64` | RFM | Tổng chi tiêu `sum(total_amount)` (GBP) trong `[T - 90d, T)` | $> 0$; 0% missing |
| 6 | `avg_order_value` | `float64` | Hành vi | Giá trị trung bình mỗi hóa đơn trong 90 ngày: `monetary / frequency` (GBP) | $> 0$; 0% missing |
| 7 | `total_quantity` | `int64` | Hành vi | Tổng số lượng sản phẩm mua `sum(quantity)` trong `[T - 90d, T)` | $\ge 1$; 0% missing |
| 8 | `unique_products` | `int64` | Hành vi | Số mã sản phẩm khác nhau `nunique(product_id)` trong `[T - 90d, T)` | $\ge 1$; 0% missing |
| 9 | `customer_age` | `float64` | Hành vi | Số ngày từ giao dịch mua hợp lệ đầu tiên được ghi nhận trước $T$: `(T - min(invoice_date < T)) / 86400s` | $\ge \text{recency}$; 0% missing |
| 10 | `avg_purchase_gap` | `float64` | Hành vi | Khoảng cách trung bình (ngày) giữa các hóa đơn hợp lệ liên tiếp trước $T$ (dùng `min(invoice_date)` mỗi hóa đơn): $(t_k - t_1)/(k - 1)$ với $k \ge 2$ | $\ge 0$ hoặc `NaN` nếu khách chỉ có **1 hóa đơn** trước $T$ *(tuyệt đối không điền 0)* |
| 11 | `orders_last_30_days` | `int64` | Hành vi ngắn hạn | Số hóa đơn mua hợp lệ `nunique(invoice_id)` trong `[T - 30d, T)` | `[0, frequency]`; 0% missing |
| 12 | `spending_last_30_days` | `float64` | Hành vi ngắn hạn | Tổng chi tiêu `sum(total_amount)` (GBP) trong `[T - 30d, T)` | `[0, monetary]`; 0% missing |
| 13 | `cancel_count` | `int64` | Hành vi hủy | Số hóa đơn hủy duy nhất (`invoice_id` bắt đầu bằng `C`/`c`, `customer_id` không null) trong `returns.parquet` thuộc `[T - 90d, T)` | $\ge 0$; 0% missing |
| 14 | `churn` | `Int64` (nullable) | Nhãn mục tiêu | `0` = có mua trong `[T, T + 30d)`; `1` = không mua; `<NA>` = snapshot thiếu 30 ngày tương lai | `{0, 1}` trong `train/val/test`; `{0, 1, <NA>}` trong `customer_snapshot` |

> **Lưu ý cho TV4 (ML Engineer):** Không đưa `customer_id`, `snapshot_date`, hoặc `churn` vào danh sách đặc trưng đầu vào mặc định; chỉ dùng 11 cột trong `FEATURE_COLUMNS`. TV2 không thực hiện scaling/imputation/outlier clipping trong dữ liệu bàn giao để TV4 tự fit imputer và scaler **chỉ trên tập `train`**.

---

## 3. Thống kê mô tả & Tương quan trên tập `train` (30,935 dòng)

Mọi thống kê đặc trưng bên dưới được tính **riêng trên tập `train`** (`2010-03-01` → `2011-05-01`) để không rò rỉ thông tin từ `val`/`test`:

| Đặc trưng | Missing (%) | Mean | Median | P95 | Median (`churn=0`) | Median (`churn=1`) | Pearson $r$ | Spearman $\rho$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `recency` | 0.00% | 36.03 | 31.47 | 82.53 | 24.28 | 35.43 | +0.1554 | +0.1538 |
| `frequency` | 0.00% | 2.06 | 1.00 | 5.00 | 2.00 | 1.00 | -0.2827 | **-0.3257** |
| `monetary` | 0.00% | 942.00 | 416.11 | 2,605.13 | 679.03 | 352.85 | -0.1590 | -0.2867 |
| `avg_order_value` | 0.00% | 407.81 | 301.00 | 1,008.86 | 324.84 | 285.75 | -0.0323 | -0.1184 |
| `total_quantity` | 0.00% | 597.82 | 239.00 | 1,538.00 | 368.00 | 199.00 | -0.0942 | -0.2620 |
| `unique_products` | 0.00% | 36.45 | 24.00 | 108.00 | 33.00 | 21.00 | -0.2075 | -0.2045 |
| `customer_age` | 0.00% | 182.87 | 149.46 | 444.43 | 194.31 | 129.43 | -0.1399 | -0.1516 |
| `avg_purchase_gap` | **26.86%** | 61.75 | 45.98 | 171.78 | **33.04** | **55.92** | +0.2542 | **+0.3066** |
| `orders_last_30_days` | 0.00% | 0.69 | 0.00 | 2.00 | 1.00 | 0.00 | -0.2131 | -0.1869 |
| `spending_last_30_days` | 0.00% | 309.85 | 0.00 | 1,091.94 | 184.45 | 0.00 | -0.1267 | -0.1846 |
| `cancel_count` | 0.00% | 0.44 | 0.00 | 2.00 | 0.00 *(mean 0.74)* | 0.00 *(mean 0.30)* | -0.2071 | -0.1840 |

**Nhận định nổi bật cho câu hỏi nghiên cứu:**
1. **`avg_purchase_gap` là tín hiệu hành vi mạnh thứ hai** (Spearman $\rho = +0.3066$, chỉ sau `frequency` $\rho = -0.3257$): nhóm khách quay lại có chu kỳ mua trung vị **33.0 ngày**, trong khi nhóm churn có chu kỳ **55.9 ngày**. Điều này cho thấy đặc trưng hành vi mở rộng mang thông tin dự báo rõ rệt ngoài bộ RFM cơ bản.
2. **Missing có chủ đích ở `avg_purchase_gap`:** 26.86% dòng trên `train` (22.30% trên toàn bộ `customer_snapshot`) bị thiếu do khách mới chỉ có đúng 1 hóa đơn hợp lệ trước $T$. Không điền `0` để tránh nhầm với khách mua lặp lại cực nhanh; TV4 nên kết hợp imputation (ví dụ median) kèm cờ chỉ báo thiếu (missing indicator) hoặc mô hình cây hỗ trợ `NaN` (XGBoost).
3. **Diễn giải cẩn trọng `cancel_count`:** Tương quan âm với churn không hàm ý việc hủy đơn giúp giữ chân khách; đây là tương quan đồng biến với cường độ mua (`frequency`), vì khách mua buôn đặt nhiều đơn hơn cũng có khả năng phát sinh nhiều hóa đơn hủy/điều chỉnh tiền tố `C` hơn trong 90 ngày.

---

## 4. Chiến lược Chia Tập Theo Thời Gian (Temporal Split)

Dữ liệu có nhãn (21 mốc snapshot, 43,395 dòng) được chia **hoàn toàn theo thời gian**, không chia ngẫu nhiên, đảm bảo cửa sổ nhãn `[T, T + 30d)` của tập trước **kết thúc hoàn toàn trước** mốc $T$ đầu tiên của tập kế tiếp:

| Tập dữ liệu | Khoảng Snapshot ($T$) | Số mốc | Cửa sổ nhãn kết thúc | Số dòng | Tỷ lệ (%) | Khách duy nhất | Tỷ lệ Churn 30d |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train.parquet`** | `2010-03-01` → `2011-05-01` | 15 | `2011-05-31 00:00` | 30,935 | 71.29% | 4,797 | **69.17%** |
| **`val.parquet`** | `2011-06-01` → `2011-08-01` | 3 | `2011-08-31 00:00` | 5,942 | 13.69% | 2,575 | **68.18%** |
| **`test.parquet`** | `2011-09-01` → `2011-11-01` | 3 | `2011-12-01 00:00` | 6,518 | 15.02% | 2,970 | **61.18%** |
| **Unlabeled current** *(chỉ trong `customer_snapshot.parquet`)* | `2011-12-01` | 1 | *Thiếu tương lai* | 2,833 | — | 2,833 | `<NA>` |
| **Tổng `customer_snapshot.parquet`** | `2010-03-01` → `2011-12-01` | **22** | — | **46,228** | — | **5,824** | — |

**Kiểm chứng không chồng lấn cửa sổ nhãn:**
- `train` kết thúc nhãn `2011-05-31` **<** `val` bắt đầu `2011-06-01` (dư 1 ngày đệm).
- `val` kết thúc nhãn `2011-08-31` **<** `test` bắt đầu `2011-09-01` (dư 1 ngày đệm).
- `test` kết thúc nhãn `2011-12-01` **<** mốc cuối dữ liệu `2011-12-09 12:50:00`.
- Lưu ý dịch chuyển mùa vụ: `test` rơi vào Q4/2011 (Sep–Nov) nên tỷ lệ churn thấp hơn (`61.18%`), nhất quán với cùng kỳ Q4/2010 trong `train` (Sep `64.5%`, Oct `62.5%`, Nov `60.1%`).

---

## 5. Phân tích Độ nhạy Horizon (30 / 60 / 90 ngày)

Do EDA của TV1 ghi nhận trung vị khoảng cách giữa hai lần mua là **32.0 ngày** (50.95% khoảng cách > 30 ngày), bảng dưới so sánh tỷ lệ không mua lại trung bình qua các mốc snapshot có đủ dữ liệu tương lai:

| Horizon tương lai | Số mốc đủ tương lai | Churn rate TB | Min | Median | Max |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **30 ngày** *(chính)* | 21 | **67.80%** | 57.13% | 67.60% | 79.40% |
| **60 ngày** *(tham khảo)* | 20 | **51.99%** | 40.79% | 51.34% | 66.99% |
| **90 ngày** *(tham khảo)* | 19 | **42.87%** | 31.22% | 41.83% | 57.85% |

- Tỷ lệ churn giảm mạnh khi kéo dài horizon (67.8% → 52.0% → 42.9%), xác nhận rằng một phần đáng kể khách hàng có chu kỳ mua 45–90 ngày. Vì vậy, nhãn churn 30 ngày cần được truyền đạt đúng là **khả năng không phát sinh đơn trong 30 ngày tới**, không đồng nghĩa khách rời bỏ vĩnh viễn.

---

## 6. Kiểm thử, Chống Leakage & Tái tạo (Reproducibility)

- **Unit tests (`tests/test_feature_engineering.py`):** **13/13 passed** (`python -m pytest tests/test_feature_engineering.py -v`), bao phủ:
  - Công thức tay kiểm chứng đủ 11 đặc trưng (đếm `invoice_id` duy nhất cho `frequency` và `cancel_count`, loại bỏ non-C và null `customer_id` trong `returns`, giữ `NaN` cho `avg_purchase_gap` khi chỉ có 1 hóa đơn).
  - **Future Perturbation Test:** thay đổi/thêm giao dịch và trả hàng tại thời điểm `>= T` không làm thay đổi dù 1 bit của bảng feature tại `T` (kiểm chứng cả trên fixture và trên dữ liệu thật tại `2011-06-01`).
  - **Exact Half-Open Boundary Tests:** kiểm tra chính xác biên `[T - 90d, T)`, `[T - 30d, T)`, và `[T, T + 30d)` tới từng giây; xác nhận trả hàng trong `[T, T + 30d)` không làm `churn` chuyển sang `0`.
  - **Temporal Split Leakage Guard:** xác nhận hàm split tự động ném lỗi `ValueError` nếu ranh giới tạo chồng lấn cửa sổ nhãn (ví dụ cắt qua tháng 2 chỉ có 28 ngày với horizon 30 ngày).
  - **Parquet Round-trip & Exact Reconciliation:** `labeled(customer_snapshot.parquet) == concat(train, val, test)` khớp chính xác từng giá trị và kiểu Arrow string.
- **Tái tạo (Reproducibility):** Chạy độc lập 2 lần pipeline đầy đủ cho SHA-256 nội dung giống hệt nhau trên cả 4 file Parquet:
  - `customer_snapshot.parquet`: `b96a052cb1019356...` (46,228 dòng)
  - `train.parquet`: `c5d19e0eafdccf59...` (30,935 dòng)
  - `val.parquet`: `8c4f7a86eca487df...` (5,942 dòng)
  - `test.parquet`: `23b6bde462366069...` (6,518 dòng)

---

## 7. Hướng dẫn chạy lại & Bàn giao cho TV3, TV4, TV5

### Chạy lại pipeline & kiểm thử từ thư mục gốc dự án

**1. Cài đặt thư viện cần thiết (Windows PowerShell / Linux / macOS):**
```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r reports/dependencies-tv2.txt
```
```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r reports/dependencies-tv2.txt
```

**2. Chạy pipeline sinh 4 file Parquet (`data/features/`) và chạy kiểm thử:**
```bash
# Sinh toàn bộ data/features/*.parquet (mất ~5 giây) và reports/feature_summary.json
python -m src.data.feature_engineering

# Chạy toàn bộ unit tests & kiểm thử chống leakage của TV2 (13/13 tests)
python -m pytest tests/test_feature_engineering.py -v
```

**3. Đọc và xác thực file Parquet trong code (TV3 / TV4 / TV5):**
```python
import pandas as pd
from src.data.feature_engineering import FEATURE_COLUMNS, validate_feature_frame

train_df = pd.read_parquet("data/features/train.parquet")
val_df = pd.read_parquet("data/features/val.parquet")
test_df = pd.read_parquet("data/features/test.parquet")
snapshots = pd.read_parquet("data/features/customer_snapshot.parquet")

validate_feature_frame(train_df, require_labels=True)
validate_feature_frame(snapshots, require_labels=False)
```

### Danh sách file bàn giao của TV2
- Mã nguồn: `src/data/feature_engineering.py`, `src/data/churn_labeling.py` (kèm re-export tương thích tại `src/models/churn_labeling.py`).
- Dữ liệu đặc trưng: `data/features/customer_snapshot.parquet`, `data/features/train.parquet`, `data/features/val.parquet`, `data/features/test.parquet`.
- Notebook phân tích đã thực thi: `notebooks/02_feature_engineering.ipynb` (8 code cells, 0 lỗi, 5 biểu đồ lưu tại `reports/figures/fe_01..fe_05_*.png`).
- Tài liệu & Kiểm thử: `reports/feature_dictionary.md`, `reports/feature_summary.json`, `tests/test_feature_engineering.py`.

### Lưu ý bàn giao theo từng thành viên
- **TV3 (Mining):** Đọc `data/features/customer_snapshot.parquet` (khóa ghép `customer_id + snapshot_date`); khi phân tích churn theo cụm chỉ lọc `churn.notna()`, còn phân cụm dự báo có thể áp dụng cho cả mốc hiện tại `2011-12-01` sau khi fit scaler/K-Means trên `train.parquet`.
- **TV4 (ML):** Đọc trực tiếp `data/features/train.parquet`, `val.parquet`, `test.parquet`. Dùng `FEATURE_COLUMNS` (11 biến) cho thí nghiệm `RFM + hành vi` và `["recency", "frequency", "monetary"]` cho ablation `RFM`. Fit imputer (`avg_purchase_gap`) và scaler **chỉ trên `train`**. Chọn mô hình & threshold trên `val`, chỉ đánh giá `test` ở bước cuối.
- **TV5 (Dashboard):** Ghép dữ liệu đa module qua khóa `(customer_id, snapshot_date)`. Với mốc hiện tại `2011-12-01` (`churn` là `<NA>`), **không hiển thị** tỷ lệ churn thực tế — chỉ hiển thị xác suất dự đoán và phân khúc.

---

## 8. Giới hạn phương pháp (Limitations)
- **Kiểm duyệt biên trái (Left-censoring):** Dữ liệu chỉ bắt đầu từ `2009-12-01`, nên `customer_age` và `avg_purchase_gap` ở các mốc snapshot sớm (`2010-03` – `2010-06`) bị giới hạn bởi ngày bắt đầu quan sát, chưa phản ánh tuổi khách hàng thực tế trước tháng 12/2009.
- **Bản chất nhãn thay thế (Proxy label):** `churn = 1` chỉ biểu thị việc không phát sinh giao dịch mua trong 30 ngày tiếp theo, không chứng minh khách hàng ngừng giao dịch vĩnh viễn.
- **Mùa vụ trên tập `test`:** Do bộ dữ liệu chỉ kéo dài 2 năm và chia theo thời gian, tập `test` (`2011-09` – `2011-11`) rơi vào mùa cao điểm Q4 có tỷ lệ churn nền thấp hơn `train`/`val`.
- **Phân phối lệch phải (Heavy-tailed):** Các biến giá trị (`monetary`, `total_quantity`, `avg_order_value`) giữ nguyên ngoại lệ mua buôn hợp lệ từ TV1; các mô hình tuyến tính và K-Means cần biến đổi `log1p` và chuẩn hóa phù hợp trên tập `train`.
