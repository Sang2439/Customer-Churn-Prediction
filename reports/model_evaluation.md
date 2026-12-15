# Dự đoán churn trong 30 ngày

**XGBoost với 11 biến, 80 cây và độ sâu 5** đạt Average Precision (AP) cao nhất trên validation, 0,85333. Với ngưỡng 0,37475013732910156, mô hình phát hiện 3.872 trong 3.988 trường hợp churn trên test, đồng thời cảnh báo nhầm 1.997 lần. Nếu chỉ có thể liên hệ với một nhóm nhỏ, nên ưu tiên theo thứ tự điểm rủi ro. Ngưỡng tối ưu F1 đánh dấu tới 90,04% số dòng test.

## Chạy lại

Dùng Python 3.12 từ thư mục gốc của dự án. Bỏ qua bước tạo đặc trưng nếu đã có ba tập trong `data/features`.

```bash
python -m pip install -r requirements.txt
python -m src.data.feature_engineering --report data/features/feature_summary.json
python -m src.models.train
python -m pytest -q
```

Trên máy Windows của lần chạy này có thể thay `python` bằng `.\.venv\python.exe`. Các thư viện đã cài sẵn trong môi trường cục bộ đó. [Notebook thực nghiệm](../notebooks/05_churn_prediction.ipynb) đọc các đầu ra đã lưu và kiểm tra lại kết quả.

## Dữ liệu và nhãn

Tại ngày đầu mỗi tháng T, xét khách có ít nhất một lượt mua hợp lệ trong 90 ngày trước T. Churn bằng 1 nếu không có lượt mua hợp lệ nào trong 30 ngày kể từ T, bằng 0 nếu có mua. Hoàn trả và hủy đơn không được tính là mua lại. Mốc 01/12/2011 thiếu thời gian theo dõi nên chỉ dùng để dự đoán. Khách có thể mua lại sau ngày thứ 30.

| Tập | Tháng xét | Số dòng | Churn = 1 | Tỷ lệ |
|---|---|---:|---:|---:|
| Train | 03/2010 – 05/2011 | 30.935 | 21.397 | 69,17% |
| Validation | 06/2011 – 08/2011 | 5.942 | 4.051 | 68,18% |
| Test | 09/2011 – 11/2011 | 6.518 | 3.988 | 61,18% |

Mỗi dòng là một cặp khách hàng và ngày xét. Một khách có thể xuất hiện ở nhiều tháng. Mã huấn luyện kiểm tra [14 cột và khóa ghép](feature_dictionary.md), nhãn đủ cả hai lớp, không thiếu nhãn và cửa sổ nhãn không chồng lấn giữa các tập. Mã SHA-256 nội dung của cả ba tập khớp [báo cáo tạo đặc trưng](feature_summary.json).

## Chọn mô hình trên validation

Loại mã khách hàng, ngày xét và nhãn khỏi đầu vào. Pipeline học trung vị để điền giá trị thiếu và tạo cờ thiếu cho `avg_purchase_gap`. Logistic Regression dùng thêm StandardScaler. Tất cả các bước học tham số chỉ dùng train. Giữ trọng số lớp mặc định vì lớp churn đã chiếm đa số. Dùng seed 42 cho các thuật toán có yếu tố ngẫu nhiên.

Chọn theo AP để ưu tiên khả năng xếp hạng khi ngân sách tiếp cận có hạn. Nếu bằng điểm, xét ROC-AUC rồi F1. Mỗi cấu hình chọn ngưỡng tối đa hóa F1 trên validation, ưu tiên ngưỡng cao hơn nếu hòa. Dự đoán 1 khi điểm lớn hơn hoặc bằng ngưỡng. Không huấn luyện lại trên validation. Sau khi chốt toàn bộ cấu hình và ngưỡng mới đọc test để đánh giá cuối.

| Mô hình | Cấu hình | AP validation | ROC-AUC | F1 | Ngưỡng |
|---|---|---:|---:|---:|---:|
| Dummy | prior | 0,68176 | 0,5000 | 0,8108 | 0,691676 |
| Logistic Regression | C = 1 | 0,84583 | 0,7464 | 0,8349 | 0,396689 |
| Random Forest | 200 cây, tối thiểu 20 mẫu mỗi lá | 0,84544 | 0,7563 | 0,8403 | 0,461712 |
| XGBoost | sâu 3, 80 cây | 0,85326 | 0,7590 | 0,8383 | 0,481843 |
| XGBoost | sâu 3, 160 cây | 0,85322 | 0,7592 | 0,8386 | 0,394665 |
| **XGBoost** | **sâu 5, 80 cây** | **0,85333** | **0,7599** | 0,8392 | 0,374750 |
| XGBoost | sâu 5, 160 cây | 0,85072 | 0,7567 | 0,8374 | 0,416178 |

XGBoost dùng learning rate 0,05 cho cả bốn cấu hình. Chênh lệch AP giữa hai cấu hình đầu bảng chỉ khoảng 0,00007. Kết quả trên một lần chia theo thời gian chưa đủ để kết luận độ sâu 5 luôn tốt hơn độ sâu 3.

## Kết quả test

| Mô hình | Precision | Recall | F1 | ROC-AUC | AP | Recall@5% | @10% | @20% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy | 0,6118 | 1,0000 | 0,7592 | 0,5000 | 0,6118 | 0,0500 | 0,1000 | 0,2001 |
| Logistic Regression | 0,6654 | 0,9619 | 0,7866 | 0,7188 | 0,7796 | 0,0717 | 0,1414 | 0,2711 |
| Random Forest | 0,6775 | 0,9501 | **0,7909** | 0,7265 | 0,7703 | 0,0654 | 0,1344 | 0,2635 |
| XGBoost | 0,6597 | 0,9709 | 0,7856 | **0,7324** | **0,7850** | 0,0702 | 0,1374 | 0,2728 |

Dummy dự đoán mọi dòng là churn, đạt recall 100% dù không phân biệt được rủi ro. Random Forest có F1 cao nhất. XGBoost vẫn là mô hình bàn giao theo tiêu chí AP đã chọn trước khi đánh giá test.

**Ma trận nhầm lẫn của XGBoost**

| Thực tế | Dự đoán có mua lại (0) | Dự đoán churn (1) |
|---|---:|---:|
| Có mua lại (0) | 533 | 1.997 |
| Churn (1) | 116 | 3.872 |

Recall@Top-K lấy số ca churn trong K% dòng điểm cao nhất chia cho tổng ca churn trong tập. Số dòng được làm tròn lên. Nếu đồng điểm ở biên, tính kỳ vọng khi chọn ngẫu nhiên trong nhóm đồng điểm. Trên toàn bộ test, 652 dòng điểm cao nhất của XGBoost bao gồm 548 ca churn, tương đương 13,74% tổng số ca. Khi lập danh sách liên hệ cho một tháng, chỉ xếp hạng các khách trong tháng đó.

## Ablation và độ quan trọng của biến

Hai lần chạy XGBoost giữ nguyên cấu hình, seed và các tập dữ liệu. Mỗi bộ biến chọn ngưỡng riêng trên validation theo cùng quy tắc. Bộ RFM chỉ gồm `recency`, `frequency` và `monetary`.

| Bộ biến | Ngưỡng | AP validation | AP test | ROC-AUC test | F1 test | Recall@20% test |
|---|---:|---:|---:|---:|---:|---:|
| RFM | 0,442156 | 0,8150 | 0,7378 | 0,6838 | 0,7859 | 0,2533 |
| RFM + 8 biến hành vi | 0,374750 | 0,8533 | 0,7850 | 0,7324 | 0,7856 | 0,2728 |

Trên test, thêm biến hành vi giúp AP tăng 0,0472 và ROC-AUC tăng 0,0486. F1 giảm khoảng 0,0003. Lợi ích thể hiện rõ ở thứ tự xếp hạng rủi ro.

Sau khi chốt mô hình, xáo trộn từng cột đầu vào trên test 10 lần và đo mức giảm AP. Ba biến có mức giảm trung bình lớn nhất là khoảng cách giữa các lần mua (`avg_purchase_gap`, 0,0985), số ngày kể từ lần mua đầu tiên (`customer_age`, 0,0109) và tổng chi tiêu (`monetary`, 0,0060). Xáo trộn cột đầu tiên cũng thay đổi vị trí các giá trị thiếu. Các biến tương quan có thể thay thế nhau hoặc tạo tổ hợp hiếm khi xáo trộn. Kết quả này mô tả cách mô hình dùng dữ liệu, không xác định nguyên nhân khách ngừng mua.

## Dự đoán cho tháng mới

Chạy từ thư mục gốc để lấy mốc mới nhất. Bỏ `--latest` nếu cần chấm toàn bộ file.

```bash
python -m src.models.predict --input data/features/customer_snapshot.parquet --latest --output outputs/latest.csv
```

Đầu vào cho lệnh trên cần `customer_id`, `snapshot_date` và 11 biến theo [từ điển đặc trưng](feature_dictionary.md). Có thể bỏ cột `churn`. Giữ nguyên giá trị thiếu của `avg_purchase_gap` để pipeline xử lý. Không cần chuẩn hóa trước.

```python
import joblib
import pandas as pd

model = joblib.load("models/best_model.joblib")
df = pd.read_parquet("data/features/customer_snapshot.parquet")
latest = df.loc[df.snapshot_date == df.snapshot_date.max()]
X = latest[list(model.feature_names_in_)]
scores = model.predict_proba(X)[:, 1]
labels = (scores >= model.churn_threshold_).astype(int)
```

Dùng `model.churn_threshold_` với xác suất lớp 1 để khớp báo cáo. Hàm `model.predict()` dùng ngưỡng mặc định của bộ phân lớp. Điểm chưa được hiệu chỉnh xác suất riêng. Chưa thể đánh giá độ chính xác tại mốc chưa có nhãn.

## File kết quả

- [Pipeline đã huấn luyện](../models/best_model.joblib) gồm bước tiền xử lý, mô hình và ngưỡng.
- [Bảng chỉ số](../outputs/model_metrics.csv) gồm các lần thử validation và kết quả test. Cột `finalist` đánh dấu cấu hình được chấm trên test, `selected` đánh dấu mô hình bàn giao. Các cột `tn, fp, fn, tp` lưu ma trận nhầm lẫn của từng cấu hình.
- [Dự đoán test](../outputs/predictions.csv) lưu khóa khách và ngày xét, xác suất, ngưỡng, dự đoán và nhãn thực tế.
- [Độ quan trọng của 11 biến](../outputs/feature_importance.csv) lưu trung bình và độ lệch chuẩn của mức giảm AP.
