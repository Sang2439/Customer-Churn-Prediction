# Phân cụm khách hàng và khai phá hành vi mua hàng

## 1. Phạm vi và đầu vào

Nghiên cứu sử dụng RFM và K-Means để phân nhóm khách hàng, đồng thời khai phá luật kết hợp
bằng FP-Growth để xác định những sản phẩm thường được mua cùng nhau.
Kết quả được phân tích nhằm đề xuất hướng chăm sóc khách hàng và bán kèm sản phẩm.
Phân tích cohort là một hướng mở rộng, chưa được triển khai trong phạm vi hiện tại.

- Dữ liệu mua sạch: 776,596 dòng mặt hàng, từ 2009-12-01 07:45:00 đến 2011-12-09 12:50:00.
- Snapshot: 46,228 dòng; đơn vị là **khách hàng tại một mốc tháng**, không phải khách hàng duy nhất.
- Train dùng để fit: 30,935 dòng, 2010-03-01 00:00:00 → 2011-05-01 00:00:00.
- Cùng một khách có thể xuất hiện trong nhiều tháng và nhiều tập thời gian; đây là thiết kế dự báo cho khách đang hoạt động.
- Nhãn churn là **không mua lại trong 30 ngày tương lai**, không phải bằng chứng rời bỏ vĩnh viễn.

## 2. Phương pháp phân cụm và chọn k

Dùng đúng ba biến `recency`, `frequency`, `monetary`. Không đưa ID, thời điểm, nhãn churn vào K-Means.
Fit `log1p` → `StandardScaler` → `KMeans` **chỉ trên train**; không cắt bỏ ngoại lệ mua buôn hợp lệ.
Mỗi k dùng `n_init=20`, `random_state=42`. Chọn Silhouette lớn nhất trên cùng một mẫu cố định
5,000 dòng train; nếu bằng điểm, ưu tiên k nhỏ hơn.
Inertia hỗ trợ đọc elbow, không dùng nhãn churn hay test để chọn k.

| k | silhouette | inertia | min_cluster_rows | max_cluster_rows | silhouette_sample_rows |
| --- | --- | --- | --- | --- | --- |
| 2 | 0.4309 | 54042.7772 | 9230 | 21705 | 5000 |
| 3 | 0.3578 | 42048.8853 | 6065 | 18180 | 5000 |
| 4 | 0.3539 | 33053.5905 | 3074 | 14491 | 5000 |
| 5 | 0.2870 | 28285.6543 | 2365 | 10215 | 5000 |
| 6 | 0.2942 | 24992.9025 | 1644 | 9530 | 5000 |
| 7 | 0.2928 | 22388.6099 | 817 | 8050 | 5000 |
| 8 | 0.2908 | 20555.2832 | 741 | 7402 | 5000 |

**Kết quả chọn k=2.** Điểm Silhouette là ước lượng trên mẫu, không phải toàn bộ train.
Các cụm là cấu trúc hình học trong không gian log-RFM; không ép thành nhãn kinh doanh có sẵn.

![Bảng điểm k](figures/dm_01_k_selection.png)

PCA fit trên ba biến log-RFM đã chuẩn hóa của train và chỉ phục vụ minh họa;
K-Means vẫn chạy trong không gian ba chiều. PC1 giữ 64.8%,
PC2 giữ 24.5% phương sai.

![PCA](figures/dm_02_pca.png)

## 3. Hồ sơ cụm và hướng giữ chân

Mean/median được tính trực tiếp từ RFM trên **thang gốc**, không diễn giải tọa độ PCA làm tiền hay ngày.
Mean dễ chịu tác động từ khách mua buôn, nên mô tả ưu tiên median.

| cluster | snapshot_rows | unique_customers | recency_median | frequency_median | monetary_median | churn_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 21705 | 4656 | 43.4104 | 1.0000 | 310.3000 | 0.7741 |
| 1 | 9230 | 2340 | 11.4299 | 3.0000 | 1114.9550 | 0.4979 |

- **Cụm 0:** 21,705 dòng khách-tháng; trung vị R=43.4 ngày, F=1.0 hóa đơn, M=£310.30. So với trung vị train, lần mua cuối cách lâu hơn hoặc bằng, tần suất thấp hơn hoặc bằng, chi tiêu thấp hơn hoặc bằng. Tỷ lệ không mua lại 30 ngày trên train: 77.4%. **Đề xuất:** Thử nhắc mua lại theo chu kỳ và khảo sát lý do gián đoạn; giới hạn ngân sách ưu đãi.
- **Cụm 1:** 9,230 dòng khách-tháng; trung vị R=11.4 ngày, F=3.0 hóa đơn, M=£1,114.95. So với trung vị train, lần mua cuối gần đây hơn, tần suất cao hơn, chi tiêu cao hơn. Tỷ lệ không mua lại 30 ngày trên train: 49.8%. **Đề xuất:** Ưu tiên chăm sóc, kiểm tra mức hài lòng và thử gợi ý sản phẩm bổ sung.

Các đề xuất là giả thuyết kinh doanh từ hồ sơ train, chưa chứng minh tác động giữ chân.
Không dùng riêng một tương quan để suy ra nguyên nhân churn.

![Hồ sơ RFM](figures/dm_03_profiles.png)

## 4. Churn theo cụm và thời gian

Pipeline đã fit được áp dụng bằng `predict` cho val/test và snapshot cuối; không fit lại scaler hoặc K-Means.
Tỷ lệ tính theo **dòng khách-tháng có nhãn**; số khách duy nhất là một chỉ tiêu khác.
Chỉ phân tích test sau khi đã chốt k; không dùng bảng này để điều chỉnh mô hình.

| split | cluster | snapshot_rows | labeled_rows | churn_rate | share_in_split |
| --- | --- | --- | --- | --- | --- |
| test | 0 | 4497 | 4497 | 0.6951 | 0.6899 |
| test | 1 | 2021 | 2021 | 0.4265 | 0.3101 |
| train | 0 | 21705 | 21705 | 0.7741 | 0.7016 |
| train | 1 | 9230 | 9230 | 0.4979 | 0.2984 |
| unlabeled_current | 0 | 1809 | 0 | — | 0.6385 |
| unlabeled_current | 1 | 1024 | 0 | — | 0.3615 |
| val | 0 | 4232 | 4232 | 0.7656 | 0.7122 |
| val | 1 | 1710 | 1710 | 0.4743 | 0.2878 |

2,833 dòng cuối chưa đủ tương lai vẫn có phân khúc, nhưng tỷ lệ churn là trống.
Dashboard phải lọc một `snapshot_date` khi muốn đếm khách tại một thời điểm.

![Churn theo cụm](figures/dm_04_cluster_churn.png)

## 5. Giỏ hàng và FP-Growth

Mỗi giỏ là tập `product_id` duy nhất theo `invoice_id` trong giao dịch mua hợp lệ.
Không dùng returns, không đếm lặp sản phẩm hay trọng số quantity. Giữ cả giỏ một sản phẩm trong mẫu số support.
Không nối hóa đơn theo khách hoặc ngày. Ma trận boolean sparse tránh dựng ma trận dense lớn.

- Số giỏ: **36,594**; số sản phẩm: **4,621**.
- Giỏ một sản phẩm: 2,758; mật độ ma trận: 0.4530%.
- `min_support=0.01`, `confidence≥0.3`, `lift>1.0`, `max_len=3`.
- Tìm được **873 itemset phổ biến**, **525 luật** thỏa điều kiện.
- Giữ nguyên ngưỡng đã cấu hình, không tự giảm ngưỡng để tạo thêm luật.

Với A và B là hai tập sản phẩm không giao nhau:

- Support(A→B) = số giỏ chứa A∪B / tổng giỏ.
- Confidence(A→B) = support(A∪B) / support(A).
- Lift(A→B) = confidence(A→B) / support(B).
- Lift > 1 cho thấy đi cùng nhau nhiều hơn mức độc lập, không chứng minh quan hệ nhân quả.

Tên hiển thị lấy mô tả xuất hiện nhiều nhất cho mỗi mã; mã sản phẩm vẫn là định danh khai phá.
Các tập sản phẩm trong CSV là JSON array đã sắp xếp, có thể đọc lại bằng `json.loads`.

| antecedents | consequents | support | confidence | lift | basket_count |
| --- | --- | --- | --- | --- | --- |
| ["22746"] | ["22745"] | 0.0104 | 0.8304 | 54.6563 | 382 |
| ["22745"] | ["22746"] | 0.0104 | 0.6871 | 54.6563 | 382 |
| ["22746"] | ["22748"] | 0.0111 | 0.8870 | 52.6904 | 408 |
| ["22748"] | ["22746"] | 0.0111 | 0.6623 | 52.6904 | 408 |
| ["22745"] | ["22748"] | 0.0129 | 0.8489 | 50.4309 | 472 |
| ["22748"] | ["22745"] | 0.0129 | 0.7662 | 50.4309 | 472 |
| ["21240"] | ["21239"] | 0.0106 | 0.6831 | 45.3672 | 388 |
| ["21239"] | ["21240"] | 0.0106 | 0.7042 | 45.3672 | 388 |
| ["21899"] | ["21900"] | 0.0112 | 0.7820 | 43.7576 | 409 |
| ["21900"] | ["21899"] | 0.0112 | 0.6254 | 43.7576 | 409 |

![Phân bố luật](figures/dm_05_association_rules.png)

### Ví dụ ứng dụng từ luật thực tế

Năm ví dụ được chọn theo lift, confidence và support ở giai đoạn đầu, không lọc theo kết quả giai đoạn sau; mỗi tập sản phẩm chỉ chọn một hướng luật.
- **CHILDS GARDEN TROWEL PINK → CHILDS GARDEN TROWEL BLUE:** giai đoạn đầu có support=1.04%, confidence=82.41%, lift=64.40; giai đoạn sau có support=0.00%, confidence=không xác định, lift=không xác định. **Hành động:** Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị. **Chỉ tiêu:** Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test.
- **POPPY'S PLAYHOUSE LIVINGROOM → POPPY'S PLAYHOUSE BEDROOM, POPPY'S PLAYHOUSE KITCHEN:** giai đoạn đầu có support=1.03%, confidence=78.21%, lift=58.10; giai đoạn sau có support=0.83%, confidence=73.60%, lift=63.47. **Hành động:** Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị. **Chỉ tiêu:** Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test.
- **POPPY'S PLAYHOUSE LIVINGROOM → POPPY'S PLAYHOUSE BEDROOM:** giai đoạn đầu có support=1.11%, confidence=84.78%, lift=54.57; giai đoạn sau có support=0.89%, confidence=78.40%, lift=54.43. **Hành động:** Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị. **Chỉ tiêu:** Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test.
- **POPPY'S PLAYHOUSE LIVINGROOM → POPPY'S PLAYHOUSE KITCHEN:** giai đoạn đầu có support=1.16%, confidence=88.66%, lift=52.21; giai đoạn sau có support=1.01%, confidence=88.80%, lift=53.86. **Hành động:** Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị. **Chỉ tiêu:** Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test.
- **COFFEE MUG DOG + BALL DESIGN → COFFEE MUG CAT + BIRD DESIGN:** giai đoạn đầu có support=1.05%, confidence=78.43%, lift=52.06; giai đoạn sau có support=0.49%, confidence=79.41%, lift=108.22. **Hành động:** Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị. **Chỉ tiêu:** Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test.

## 6. Giới hạn và cách đọc

- Luật dùng **toàn kỳ** để mô tả lịch sử, không dùng luật này làm feature churn mặc định. Mục 10 đánh giá thời gian bằng một bộ luật riêng chỉ học từ giai đoạn đầu.
- Nếu xây recommender để đánh giá dự báo, cần khai phá trên giai đoạn train và kiểm tra trên giai đoạn sau.
- Các snapshot của cùng một khách có tương quan; các dòng không phải quan sát khách độc lập.
- Silhouette đo độ tách cụm, không đo hiệu quả giữ chân; chưa có A/B test cho các chiến lược.
- Test nằm ở mùa Q4, tỷ lệ không mua lại có thể thay đổi theo mùa.
- Các luật hoán đổi hướng có thể xuất phát từ cùng một itemset, không phải các phát hiện độc lập.
- `max_len=3` chỉ xét itemset tối đa ba mã, không bao phủ mọi combo dài hơn.
- ID cụm không có thứ tự tốt/xấu; không so trực tiếp số cụm giữa các lần huấn luyện khác cấu hình.

## 7. Hướng dẫn tái lập kết quả

Chạy từ thư mục gốc, với `.venv` đang kích hoạt:

```powershell
python -m pip install -r reports/dependencies-tv3.txt
python -m src.data.feature_engineering  # nếu chưa có data/features
python -m src.mining.run_behavior_mining
python -m pytest tests/test_behavior_mining.py tests/test_feature_engineering.py -v --junitxml=reports/test_results_tv3.xml
python -m src.mining.build_notebooks --execute
python -m src.mining.verify_delivery
```

Có thể chạy từng nhánh: `python -m src.mining.clustering` và `python -m src.mining.association_rules`.
FP-Growth hỗ trợ `--min-support`, `--min-confidence`, `--min-lift`, `--max-len` để thử có kiểm soát.
Sau khi chạy riêng, dùng `python -m src.mining.run_behavior_mining --report-only` để cập nhật báo cáo và manifest.

| File | Nội dung |
| --- | --- |
| `outputs/customer_segments.csv` | Toàn bộ snapshot, khóa customer_id + snapshot_date, split, cluster, PCA; giữ churn trống ở mốc cuối |
| `outputs/cluster_profiles.csv` | Hồ sơ cụm trên thang gốc, tách theo split |
| `outputs/cluster_scores.csv` | Điểm k=2–8 và cỡ mẫu Silhouette |
| `outputs/association_rules.csv` | Mã/tên sản phẩm, support/confidence/lift và số giỏ |
| `outputs/frequent_itemsets.csv` | Itemset phổ biến và độ dài |
| `models/clustering_pipeline.joblib` | Pipeline log1p + scaler + K-Means; gọi predict bằng DataFrame ba cột RFM |
| `models/clustering_pca.joblib` | PCA minh họa, nhận đầu vào sau pipeline preprocessing |
| `notebooks/03_clustering.ipynb` | Phân tích RFM, lựa chọn số cụm và trực quan hóa PCA |
| `notebooks/04_association_rules.ipynb` | Khai phá luật kết hợp và phân tích ứng dụng |
| `reports/behavior_mining_manifest.json` | Phiên bản thư viện, SHA-256 đầu vào/đầu ra và cấu hình |

Các CSV kết quả phân tích và hai mô hình phân cụm được cho phép lưu trên Git bằng ngoại lệ cụ thể trong `.gitignore`.
Dùng cùng phiên bản thư viện trong `reports/mining-environment-lock.txt` khi nạp mô hình đã lưu;
hoặc chạy lại pipeline để tái tạo. Các dữ liệu thô và đặc trưng vẫn theo cấu hình Git trước đó.

Ví dụ áp dụng mô hình cho mốc cuối:

```python
import joblib
import pandas as pd
from src.mining.clustering import RFM_COLUMNS
snapshots = pd.read_parquet('data/features/customer_snapshot.parquet')
current = snapshots.loc[snapshots.snapshot_date.eq(snapshots.snapshot_date.max())].copy()
pipeline = joblib.load('models/clustering_pipeline.joblib')
current['cluster'] = pipeline.predict(current[RFM_COLUMNS])
```

## 8. Tài liệu thuật toán

- [scikit-learn: Silhouette](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html).
- [mlxtend: FP-Growth](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/fpgrowth/).
- [mlxtend: Association rules](https://rasbt.github.io/mlxtend/user_guide/frequent_patterns/association_rules/).

## 9. Kiểm tra tính nhất quán của kết quả

Kết quả lưu tại [delivery_validation_tv3.json](delivery_validation_tv3.json),
log kiểm thử tại [test_results_tv3.xml](test_results_tv3.xml).

- 21 kiểm thử tạo đặc trưng, phân cụm và khai phá luật đạt; không lỗi hoặc bỏ qua.
- Đối soát 46,228 dòng phân khúc với dữ liệu snapshot gốc: giá trị đầu vào và khóa được giữ nguyên.
- Scaler khớp thống kê log-RFM train; mô hình nạp lại cho cùng dự đoán; tọa độ PCA và hồ sơ cụm khớp dữ liệu xuất.
- Đếm lại độc lập 525 luật và 873 itemset từ tập hóa đơn gốc: support/confidence/lift và số giỏ khớp.
- Cả hai notebook đã chạy hết, không có output lỗi, lưu tổng cộng 5 biểu đồ trong notebook.

Nếu thay đổi đầu vào hoặc cấu hình, chạy lại toàn bộ quy trình kiểm thử, notebook và verify_delivery trước khi cập nhật báo cáo.

## 10. Kiểm tra độ ổn định và đánh giá theo thời gian

### 10.1. Độ ổn định phân cụm

Lặp lại sweep k=2–8 trên **train** với năm seed [7, 21, 42, 84, 123]; mỗi seed đổi đồng thời
khởi tạo K-Means và mẫu Silhouette gồm 2,000 dòng. Mỗi fit vẫn dùng n_init=20.
Đây là kiểm tra độ nhạy kết hợp, chưa phải bootstrap và chưa tách riêng tác động của khởi tạo với chọn mẫu.
Không dùng validation/test hay churn để chọn lại mô hình. Giữ nguyên mô hình chính đã lưu.

| k | silhouette_mean | silhouette_std | silhouette_min | silhouette_max |
| --- | --- | --- | --- | --- |
| 2 | 0.4344 | 0.0045 | 0.4312 | 0.4421 |
| 3 | 0.3647 | 0.0044 | 0.3571 | 0.3686 |
| 4 | 0.3550 | 0.0110 | 0.3416 | 0.3713 |
| 5 | 0.2891 | 0.0068 | 0.2839 | 0.2989 |
| 6 | 0.2955 | 0.0066 | 0.2898 | 0.3048 |
| 7 | 0.2976 | 0.0068 | 0.2902 | 0.3048 |
| 8 | 0.2944 | 0.0048 | 0.2868 | 0.3000 |

Số lần chọn từng k: **{'2': 5}**.
Adjusted Rand Index (ARI) so với mô hình chính trên toàn bộ train: trung bình
**0.9956**, nhỏ nhất **0.9912**. ARI so sánh phân nhóm
không phụ thuộc cách đánh số cụm; gần 1 thể hiện mức nhất quán cao.
Chi tiết từng seed và k: `cluster_stability_runs.csv`, `cluster_stability_scores.csv`.
Kết quả chỉ phản ánh độ nhạy trên tập seed và mẫu đã thử, không bảo đảm ổn định trên mọi dữ liệu mới.

### 10.2. Luật trên giai đoạn sau

Khai phá một bộ luật **riêng** từ các hóa đơn trước **2011-06-01**, gồm 25,556 giỏ.
Cố định toàn bộ bộ luật này, tính lại chỉ số trên 11,038 giỏ từ
2011-06-01 07:37:00 đến 2011-12-09 12:50:00. Không cắt một hóa đơn giữa hai giai đoạn.
Giữ cả giỏ một sản phẩm và luật không còn xuất hiện. Nếu vế trái không xuất hiện,
confidence để trống; nếu vế trái hoặc phải không xuất hiện, lift để trống.
Không chọn ngưỡng theo kết quả giai đoạn sau và không diễn giải kiểm tra này thành A/B test.

- Luật tìm được ở giai đoạn đầu: **543**.
- Còn đạt support≥0,01, confidence≥0,30, lift>1 ở giai đoạn sau: **311/543 (57.3%)**.
- Không có lần xuất hiện chung ở giai đoạn sau: **5**.
- Confidence không xác định do không xuất hiện vế trái: **4**.

Đọc từng luật, gồm mức thay đổi confidence/support và trạng thái vượt ngưỡng tại
`outputs/association_rules_temporal.csv`. Đây là bộ luật học từ giai đoạn đầu,
khác với 525 luật mô tả toàn kỳ; không coi hai bộ là cùng một thí nghiệm.
Hai giai đoạn có độ dài và mùa vụ khác nhau, nên thay đổi chỉ số có thể phản ánh dịch chuyển nhu cầu.

### 10.3. Độ nhạy ngưỡng và ứng dụng

So sánh ngưỡng support 0,005 / 0,01 / 0,02 và confidence 0,30 / 0,50 **chỉ trên giai đoạn đầu**.
Giữ lift>1, max_len=3. Bảng mô tả số lượng kết quả, không chứng minh ngưỡng nào đem lại lợi nhuận cao nhất.

| min_support | min_confidence | frequent_itemsets | rules |
| --- | --- | --- | --- |
| 0.0050 | 0.3000 | 3238 | 2858 |
| 0.0050 | 0.5000 | 3238 | 1372 |
| 0.0100 | 0.3000 | 925 | 543 |
| 0.0100 | 0.5000 | 925 | 250 |
| 0.0200 | 0.3000 | 241 | 51 |
| 0.0200 | 0.5000 | 241 | 17 |

Năm luật tiêu biểu không lặp cùng tập sản phẩm được trình bày tại mục 5 và lưu trong
`outputs/rule_application_examples.csv`, gồm tên sản phẩm, chỉ số hai giai đoạn, hành động và KPI.
Hành động cho từng cụm dựa trên hồ sơ train:

| cluster | action | evaluation_kpi |
| --- | --- | --- |
| 0 | Nhắc mua lại theo chu kỳ; khảo sát lý do gián đoạn; giới hạn ưu đãi. | Tỷ lệ mua lại trong 30 ngày; lợi nhuận sau chi phí ưu đãi; tỷ lệ từ chối nhận tin. |
| 1 | Chăm sóc sau mua; gợi ý sản phẩm bổ sung phù hợp giỏ hàng. | Tỷ lệ mua lại trong 30 ngày; lợi nhuận sau chi phí ưu đãi; tỷ lệ từ chối nhận tin. |

Các đề xuất chưa được thử nghiệm trên khách hàng. Phân tích cohort và so sánh thêm thuật toán
là hướng mở rộng; không cần tăng số cụm chỉ để tạo nhiều tên phân khúc hơn.
