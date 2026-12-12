"""Run behavior mining end-to-end and write the Vietnamese analysis report.

python -m src.mining.run_behavior_mining
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import pandas as pd

from src.data.preprocessing import PROJECT_ROOT
from src.mining.clustering import run_clustering
from src.mining.association_rules import run_association_rules
from src.mining.robustness import run_robustness


def markdown_table(frame: pd.DataFrame) -> str:
    """Small Markdown table without adding a tabulate dependency."""
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "/").replace("\n", " ")
    rows = ["| " + " | ".join(map(str, frame.columns)) + " |",
            "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    rows.extend("| " + " | ".join(cell(v) for v in row) + " |"
                for row in frame.itertuples(index=False, name=None))
    return "\n".join(rows)


def write_report(root: Path = PROJECT_ROOT) -> Path:
    root = Path(root)
    cluster = json.loads((root / "reports/clustering_summary.json").read_text(encoding="utf-8"))
    association = json.loads((root / "reports/association_summary.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(root / "outputs/cluster_scores.csv")
    profiles = pd.read_csv(root / "outputs/cluster_profiles.csv")
    rules = pd.read_csv(root / "outputs/association_rules.csv")
    train = profiles.loc[profiles.split.eq("train")]
    segments = pd.read_csv(root / "outputs/customer_segments.csv", dtype={"customer_id": "string"})
    medians = segments.loc[segments.split.eq("train"), ["recency", "frequency", "monetary"]].median()
    descriptions = []
    for row in train.itertuples():
        recency = "gần đây hơn" if row.recency_median < medians.recency else "cách lâu hơn hoặc bằng"
        frequency = "cao hơn" if row.frequency_median > medians.frequency else "thấp hơn hoặc bằng"
        monetary = "cao hơn" if row.monetary_median > medians.monetary else "thấp hơn hoặc bằng"
        if row.recency_median >= medians.recency:
            action = "Thử nhắc mua lại theo chu kỳ và khảo sát lý do gián đoạn; giới hạn ngân sách ưu đãi."
        elif row.monetary_median > medians.monetary:
            action = "Ưu tiên chăm sóc, kiểm tra mức hài lòng và thử gợi ý sản phẩm bổ sung."
        else:
            action = "Thử hướng dẫn sau mua và gợi ý lần mua tiếp theo phù hợp giỏ hàng."
        descriptions.append(
            f"- **Cụm {row.cluster}:** {row.snapshot_rows:,} dòng khách-tháng; "
            f"trung vị R={row.recency_median:.1f} ngày, F={row.frequency_median:.1f} hóa đơn, "
            f"M=£{row.monetary_median:,.2f}. So với trung vị train, lần mua cuối {recency}, "
            f"tần suất {frequency}, chi tiêu {monetary}. Tỷ lệ không mua lại 30 ngày "
            f"trên train: {row.churn_rate:.1%}. **Đề xuất:** {action}"
        )
    applications = []
    for row in rules.head(5).itertuples():
        antecedent = ", ".join(json.loads(row.antecedent_names))
        consequent = ", ".join(json.loads(row.consequent_names))
        applications.append(
            f"- **{antecedent} → {consequent}:** support={row.support:.2%}, "
            f"confidence={row.confidence:.2%}, lift={row.lift:.2f}, "
            f"xuất hiện cùng trong {row.basket_count:,} hóa đơn. "
            "Có thể thử gợi ý sản phẩm vế phải khi giỏ đã có đủ sản phẩm vế trái; "
            "đánh giá bằng thử nghiệm trước khi áp dụng rộng."
        )
    if not applications:
        applications = ["Không có luật vượt ngưỡng hiện tại; xem lại ngưỡng dựa trên tài nguyên và mục tiêu, không tự diễn giải luật rỗng."]
    example_path = root / "outputs/rule_application_examples.csv"
    if example_path.exists():
        applications = []
        for row in pd.read_csv(example_path).itertuples():
            def metric(value, percentage=False):
                return "không xác định" if pd.isna(value) else (f"{value:.2%}" if percentage else f"{value:.2f}")
            left = ", ".join(json.loads(row.antecedent_names))
            right = ", ".join(json.loads(row.consequent_names))
            applications.append(
                f"- **{left} → {right}:** giai đoạn đầu có support={row.support_early:.2%}, "
                f"confidence={row.confidence_early:.2%}, lift={row.lift_early:.2f}; "
                f"giai đoạn sau có support={metric(row.support_later, True)}, "
                f"confidence={metric(row.confidence_later, True)}, lift={metric(row.lift_later)}. "
                f"**Hành động:** {row.action} **Chỉ tiêu:** {row.evaluation_kpi}"
            )
        applications.insert(0, "Năm ví dụ được chọn theo lift, confidence và support ở giai đoạn đầu, "
                            "không lọc theo kết quả giai đoạn sau; mỗi tập sản phẩm chỉ chọn một hướng luật.")
    report = f"""# Phân cụm khách hàng và khai phá hành vi mua hàng

## 1. Phạm vi và đầu vào

Nghiên cứu sử dụng RFM và K-Means để phân nhóm khách hàng, đồng thời khai phá luật kết hợp
bằng FP-Growth để xác định những sản phẩm thường được mua cùng nhau.
Kết quả được phân tích nhằm đề xuất hướng chăm sóc khách hàng và bán kèm sản phẩm.
Phân tích cohort là một hướng mở rộng, chưa được triển khai trong phạm vi hiện tại.

- Dữ liệu mua sạch: {association['transaction_rows']:,} dòng mặt hàng, từ {association['start']} đến {association['end']}.
- Snapshot: {cluster['segment_rows']:,} dòng; đơn vị là **khách hàng tại một mốc tháng**, không phải khách hàng duy nhất.
- Train dùng để fit: {cluster['fit_rows']:,} dòng, {cluster['fit_snapshot_start']} → {cluster['fit_snapshot_end']}.
- Cùng một khách có thể xuất hiện trong nhiều tháng và nhiều tập thời gian; đây là thiết kế dự báo cho khách đang hoạt động.
- Nhãn churn là **không mua lại trong 30 ngày tương lai**, không phải bằng chứng rời bỏ vĩnh viễn.

## 2. Phương pháp phân cụm và chọn k

Dùng đúng ba biến `recency`, `frequency`, `monetary`. Không đưa ID, thời điểm, nhãn churn vào K-Means.
Fit `log1p` → `StandardScaler` → `KMeans` **chỉ trên train**; không cắt bỏ ngoại lệ mua buôn hợp lệ.
Mỗi k dùng `n_init=20`, `random_state=42`. Chọn Silhouette lớn nhất trên cùng một mẫu cố định
{cluster['silhouette_sample_rows']:,} dòng train; nếu bằng điểm, ưu tiên k nhỏ hơn.
Inertia hỗ trợ đọc elbow, không dùng nhãn churn hay test để chọn k.

{markdown_table(scores)}

**Kết quả chọn k={cluster['selected_k']}.** Điểm Silhouette là ước lượng trên mẫu, không phải toàn bộ train.
Các cụm là cấu trúc hình học trong không gian log-RFM; không ép thành nhãn kinh doanh có sẵn.

![Bảng điểm k](figures/dm_01_k_selection.png)

PCA fit trên ba biến log-RFM đã chuẩn hóa của train và chỉ phục vụ minh họa;
K-Means vẫn chạy trong không gian ba chiều. PC1 giữ {cluster['pca_explained_variance_ratio'][0]:.1%},
PC2 giữ {cluster['pca_explained_variance_ratio'][1]:.1%} phương sai.

![PCA](figures/dm_02_pca.png)

## 3. Hồ sơ cụm và hướng giữ chân

Mean/median được tính trực tiếp từ RFM trên **thang gốc**, không diễn giải tọa độ PCA làm tiền hay ngày.
Mean dễ chịu tác động từ khách mua buôn, nên mô tả ưu tiên median.

{markdown_table(train[['cluster', 'snapshot_rows', 'unique_customers', 'recency_median', 'frequency_median', 'monetary_median', 'churn_rate']])}

{chr(10).join(descriptions)}

Các đề xuất là giả thuyết kinh doanh từ hồ sơ train, chưa chứng minh tác động giữ chân.
Không dùng riêng một tương quan để suy ra nguyên nhân churn.

![Hồ sơ RFM](figures/dm_03_profiles.png)

## 4. Churn theo cụm và thời gian

Pipeline đã fit được áp dụng bằng `predict` cho val/test và snapshot cuối; không fit lại scaler hoặc K-Means.
Tỷ lệ tính theo **dòng khách-tháng có nhãn**; số khách duy nhất là một chỉ tiêu khác.
Chỉ phân tích test sau khi đã chốt k; không dùng bảng này để điều chỉnh mô hình.

{markdown_table(profiles[['split', 'cluster', 'snapshot_rows', 'labeled_rows', 'churn_rate', 'share_in_split']])}

{cluster['unlabeled_rows']:,} dòng cuối chưa đủ tương lai vẫn có phân khúc, nhưng tỷ lệ churn là trống.
Dashboard phải lọc một `snapshot_date` khi muốn đếm khách tại một thời điểm.

![Churn theo cụm](figures/dm_04_cluster_churn.png)

## 5. Giỏ hàng và FP-Growth

Mỗi giỏ là tập `product_id` duy nhất theo `invoice_id` trong giao dịch mua hợp lệ.
Không dùng returns, không đếm lặp sản phẩm hay trọng số quantity. Giữ cả giỏ một sản phẩm trong mẫu số support.
Không nối hóa đơn theo khách hoặc ngày. Ma trận boolean sparse tránh dựng ma trận dense lớn.

- Số giỏ: **{association['baskets']:,}**; số sản phẩm: **{association['products']:,}**.
- Giỏ một sản phẩm: {association['singleton_baskets']:,}; mật độ ma trận: {association['density']:.4%}.
- `min_support={association['min_support']}`, `confidence≥{association['min_confidence']}`, `lift>{association['lift_strictly_greater_than']}`, `max_len={association['max_len']}`.
- Tìm được **{association['frequent_itemsets']:,} itemset phổ biến**, **{association['rules']:,} luật** thỏa điều kiện.
- Giữ nguyên ngưỡng đã cấu hình, không tự giảm ngưỡng để tạo thêm luật.

Với A và B là hai tập sản phẩm không giao nhau:

- Support(A→B) = số giỏ chứa A∪B / tổng giỏ.
- Confidence(A→B) = support(A∪B) / support(A).
- Lift(A→B) = confidence(A→B) / support(B).
- Lift > 1 cho thấy đi cùng nhau nhiều hơn mức độc lập, không chứng minh quan hệ nhân quả.

Tên hiển thị lấy mô tả xuất hiện nhiều nhất cho mỗi mã; mã sản phẩm vẫn là định danh khai phá.
Các tập sản phẩm trong CSV là JSON array đã sắp xếp, có thể đọc lại bằng `json.loads`.

{markdown_table(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift', 'basket_count']].head(10))}

![Phân bố luật](figures/dm_05_association_rules.png)

### Ví dụ ứng dụng từ luật thực tế

{chr(10).join(applications)}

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
"""
    validation_path = root / "reports/delivery_validation_tv3.json"
    if validation_path.exists():
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        report += f"""
## 9. Kiểm tra tính nhất quán của kết quả

Kết quả lưu tại [delivery_validation_tv3.json](delivery_validation_tv3.json),
log kiểm thử tại [test_results_tv3.xml](test_results_tv3.xml).

- {validation['unit_tests']} kiểm thử tạo đặc trưng, phân cụm và khai phá luật đạt; không lỗi hoặc bỏ qua.
- Đối soát {validation['snapshot_rows']:,} dòng phân khúc với dữ liệu snapshot gốc: giá trị đầu vào và khóa được giữ nguyên.
- Scaler khớp thống kê log-RFM train; mô hình nạp lại cho cùng dự đoán; tọa độ PCA và hồ sơ cụm khớp dữ liệu xuất.
- Đếm lại độc lập {validation['rules_independently_recounted']:,} luật và {validation['itemsets_independently_recounted']:,} itemset từ tập hóa đơn gốc: support/confidence/lift và số giỏ khớp.
- Cả hai notebook đã chạy hết, không có output lỗi, lưu tổng cộng 5 biểu đồ trong notebook.

Nếu thay đổi đầu vào hoặc cấu hình, chạy lại toàn bộ quy trình kiểm thử, notebook và verify_delivery trước khi cập nhật báo cáo.
"""
    robustness_path = root / "reports/robustness_summary.json"
    if robustness_path.exists():
        robust = json.loads(robustness_path.read_text(encoding="utf-8"))
        stability = pd.read_csv(root / "outputs/cluster_stability_summary.csv")
        sensitivity = pd.read_csv(root / "outputs/association_threshold_sensitivity.csv")
        actions = pd.read_csv(root / "outputs/segment_actions.csv")
        total = robust['early_rule_count']
        retained = robust['rules_retaining_thresholds']
        retention = retained / total if total else 0
        report += f"""
## 10. Kiểm tra độ ổn định và đánh giá theo thời gian

### 10.1. Độ ổn định phân cụm

Lặp lại sweep k=2–8 trên **train** với năm seed {robust['seeds']}; mỗi seed đổi đồng thời
khởi tạo K-Means và mẫu Silhouette gồm {robust['sample_size']:,} dòng. Mỗi fit vẫn dùng n_init=20.
Đây là kiểm tra độ nhạy kết hợp, chưa phải bootstrap và chưa tách riêng tác động của khởi tạo với chọn mẫu.
Không dùng validation/test hay churn để chọn lại mô hình. Giữ nguyên mô hình chính đã lưu.

{markdown_table(stability)}

Số lần chọn từng k: **{robust['selected_k_counts']}**.
Adjusted Rand Index (ARI) so với mô hình chính trên toàn bộ train: trung bình
**{robust['ari_mean']:.4f}**, nhỏ nhất **{robust['ari_min']:.4f}**. ARI so sánh phân nhóm
không phụ thuộc cách đánh số cụm; gần 1 thể hiện mức nhất quán cao.
Chi tiết từng seed và k: `cluster_stability_runs.csv`, `cluster_stability_scores.csv`.
Kết quả chỉ phản ánh độ nhạy trên tập seed và mẫu đã thử, không bảo đảm ổn định trên mọi dữ liệu mới.

### 10.2. Luật trên giai đoạn sau

Khai phá một bộ luật **riêng** từ các hóa đơn trước **2011-06-01**, gồm {robust['early_baskets']:,} giỏ.
Cố định toàn bộ bộ luật này, tính lại chỉ số trên {robust['later_baskets']:,} giỏ từ
{robust['later_start']} đến {robust['later_end']}. Không cắt một hóa đơn giữa hai giai đoạn.
Giữ cả giỏ một sản phẩm và luật không còn xuất hiện. Nếu vế trái không xuất hiện,
confidence để trống; nếu vế trái hoặc phải không xuất hiện, lift để trống.
Không chọn ngưỡng theo kết quả giai đoạn sau và không diễn giải kiểm tra này thành A/B test.

- Luật tìm được ở giai đoạn đầu: **{total:,}**.
- Còn đạt support≥0,01, confidence≥0,30, lift>1 ở giai đoạn sau: **{retained:,}/{total:,} ({retention:.1%})**.
- Không có lần xuất hiện chung ở giai đoạn sau: **{robust['zero_later_union']}**.
- Confidence không xác định do không xuất hiện vế trái: **{robust['undefined_later_confidence']}**.

Đọc từng luật, gồm mức thay đổi confidence/support và trạng thái vượt ngưỡng tại
`outputs/association_rules_temporal.csv`. Đây là bộ luật học từ giai đoạn đầu,
khác với 525 luật mô tả toàn kỳ; không coi hai bộ là cùng một thí nghiệm.
Hai giai đoạn có độ dài và mùa vụ khác nhau, nên thay đổi chỉ số có thể phản ánh dịch chuyển nhu cầu.

### 10.3. Độ nhạy ngưỡng và ứng dụng

So sánh ngưỡng support 0,005 / 0,01 / 0,02 và confidence 0,30 / 0,50 **chỉ trên giai đoạn đầu**.
Giữ lift>1, max_len=3. Bảng mô tả số lượng kết quả, không chứng minh ngưỡng nào đem lại lợi nhuận cao nhất.

{markdown_table(sensitivity)}

Năm luật tiêu biểu không lặp cùng tập sản phẩm được trình bày tại mục 5 và lưu trong
`outputs/rule_application_examples.csv`, gồm tên sản phẩm, chỉ số hai giai đoạn, hành động và KPI.
Hành động cho từng cụm dựa trên hồ sơ train:

{markdown_table(actions[['cluster', 'action', 'evaluation_kpi']])}

Các đề xuất chưa được thử nghiệm trên khách hàng. Phân tích cohort và so sánh thêm thuật toán
là hướng mở rộng; không cần tăng số cụm chỉ để tạo nhiều tên phân khúc hơn.
"""
    path = root / "reports/behavior_mining.md"
    path.write_text(report, encoding="utf-8")
    return path


def write_manifest(root: Path):
    paths = [root / "data/processed/transactions.parquet"]
    paths += list((root / "data/features").glob("*.parquet"))
    paths += list((root / "outputs").glob("*.csv"))
    paths += list((root / "models").glob("clustering*.joblib"))
    paths += [root / "notebooks" / name for name in ("03_clustering.ipynb", "04_association_rules.ipynb")
              if (root / "notebooks" / name).exists()]
    paths += list((root / "src/mining").glob("*.py"))
    paths += [root / "reports" / name for name in (
        "behavior_mining.md", "clustering_summary.json", "association_summary.json",
        "delivery_validation_tv3.json", "test_results_tv3.xml", "dependencies-tv3.txt",
        "robustness_summary.json", "mining-environment-lock.txt")
        if (root / "reports" / name).exists()]
    manifest = {
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in
                     ("pandas", "numpy", "scipy", "scikit-learn", "mlxtend", "joblib", "matplotlib")},
        "files": {str(path.relative_to(root)).replace("\\", "/"):
                  {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                  for path in sorted(paths)},
        "clustering": json.loads((root / "reports/clustering_summary.json").read_text(encoding="utf-8")),
        "association": json.loads((root / "reports/association_summary.json").read_text(encoding="utf-8")),
    }
    (root / "reports/behavior_mining_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        print("[1/4] Fit train-only clustering k=2..8", flush=True)
        print(json.dumps(run_clustering(args.root)), flush=True)
        print("[2/4] Build sparse baskets and run FP-Growth", flush=True)
        print(json.dumps(run_association_rules(args.root)), flush=True)
        print("[3/4] Stability and temporal evaluation", flush=True)
        print(json.dumps(run_robustness(args.root)), flush=True)
    # Freeze the actual environment used for these trusted repository artifacts.
    import subprocess
    import sys
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (args.root / "reports/mining-environment-lock.txt").write_text(frozen, encoding="utf-8")
    print("[4/4] Write report and reproducibility manifest", flush=True)
    print(write_report(args.root))
    write_manifest(args.root)


if __name__ == "__main__":
    main()
