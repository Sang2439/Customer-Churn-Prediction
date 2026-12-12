"""Build behavior mining notebooks; --execute uses this Python interpreter.

python -m src.mining.build_notebooks --execute
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient

from src.data.preprocessing import PROJECT_ROOT


def build_notebooks(root: Path = PROJECT_ROOT, execute: bool = False):
    root = Path(root).resolve()
    setup = """from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
if not (ROOT / 'src').is_dir():
    raise RuntimeError('Run this notebook from the project root or notebooks directory')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import json
import pandas as pd
from IPython.display import display, Image
"""
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    clustering = [
        md("""# Phân tích RFM và phân cụm khách hàng

Mục tiêu là phân nhóm khách hàng theo mức độ gần đây, tần suất và giá trị mua hàng.
Mỗi dòng dữ liệu là một khách hàng tại một mốc tháng.
Fit log1p, StandardScaler, K-Means và PCA chỉ trên **train**.
Chọn k=2–8 bằng Silhouette train, không dùng nhãn churn để phân cụm hoặc chọn k.
PCA dùng để minh họa kết quả. Phương pháp, diễn giải và giới hạn được trình bày trong `reports/behavior_mining.md`."""),
        code(setup),
        md("## 1. Kiểm tra đầu vào và RFM trên thang gốc\nR=ngày từ lần mua cuối, F=số hóa đơn, M=chi tiêu GBP trong 90 ngày."),
        code("""train = pd.read_parquet(ROOT / 'data/features/train.parquet')
from src.mining.clustering import RFM_COLUMNS, run_clustering
display(train[RFM_COLUMNS].describe())
display(train.groupby('snapshot_date').size().rename('customer_month_rows').to_frame())"""),
        md("## 2. Fit và so sánh k\nDùng cùng mẫu tối đa 5.000 dòng train để tính Silhouette cho mọi k, seed=42, n_init=20. Snapshot đánh giá chỉ được predict."),
        code("""summary = run_clustering(ROOT)
display(summary)
scores = pd.read_csv(ROOT / 'outputs/cluster_scores.csv')
display(scores)
display(Image(filename=str(ROOT / 'reports/figures/dm_01_k_selection.png')))"""),
        md("## 3. PCA minh họa\nPCA fit trên train sau log và scaling. Tọa độ không phải số ngày hay tiền; K-Means vẫn dùng ba biến RFM."),
        code("display(Image(filename=str(ROOT / 'reports/figures/dm_02_pca.png')))"),
        md("## 4. Hồ sơ cụm\nĐọc median và mean trên thang gốc; số dòng khách-tháng khác số khách duy nhất. Không ép tên cụm."),
        code("""profiles = pd.read_csv(ROOT / 'outputs/cluster_profiles.csv')
display(profiles.loc[profiles.split.eq('train')])
display(Image(filename=str(ROOT / 'reports/figures/dm_03_profiles.png')))"""),
        md("## 5. Churn theo cụm\nChurn là không mua lại 30 ngày. Phân tích val/test sau khi đã chốt mô hình; không dùng test để chỉnh k. Mốc cuối chưa đủ tương lai phải để churn trống."),
        code("""display(profiles[['split', 'cluster', 'snapshot_rows', 'labeled_rows', 'churn_rate']])
display(Image(filename=str(ROOT / 'reports/figures/dm_04_cluster_churn.png')))
segments = pd.read_csv(ROOT / 'outputs/customer_segments.csv', dtype={'customer_id': 'string'})
current = segments.loc[segments.snapshot_date.eq(segments.snapshot_date.max())]
display(current.groupby('cluster').size().rename('current_customers').to_frame())"""),
        md("## 6. Diễn giải và ứng dụng\nĐề xuất dưới đây dựa vào hồ sơ train, chưa phải bằng chứng hiệu quả can thiệp. Chạy pipeline tổng để cập nhật báo cáo từ cả hai nhánh."),
        code("""from IPython.display import Markdown
report = ROOT / 'reports/behavior_mining.md'
if report.exists():
    text = report.read_text(encoding='utf-8')
    section = text.split('## 3. Hồ sơ cụm và hướng giữ chân')[1].split('## 4.')[0]
    display(Markdown(section.replace('(figures/', '(../reports/figures/')))
else:
    print('Run python -m src.mining.run_behavior_mining to generate the report.')"""),
    ]
    association = [
        md("""# Khai phá giỏ hàng với FP-Growth

Mục tiêu là phát hiện những nhóm sản phẩm thường được mua cùng nhau và đề xuất ứng dụng bán kèm.
Một giỏ là tập mã sản phẩm duy nhất trong một hóa đơn mua hợp lệ.
Giữ giỏ một sản phẩm trong mẫu số support; không dùng hóa đơn hủy/trả.
Phân tích toàn kỳ có tính mô tả, chưa phải đánh giá recommender trên dữ liệu tương lai."""),
        code(setup),
        md("## 1. Kiểm tra hóa đơn đầu vào\nDòng mặt hàng lặp mã sản phẩm trong cùng hóa đơn chỉ có một lần hiện diện trong giỏ."),
        code("""transactions = pd.read_parquet(ROOT / 'data/processed/transactions.parquet')
display(pd.Series({
    'purchase_rows': len(transactions),
    'invoices': transactions.invoice_id.nunique(),
    'products': transactions.product_id.nunique(),
    'invoice_product_pairs': len(transactions[['invoice_id', 'product_id']].drop_duplicates())
}).to_frame('count'))"""),
        md("## 2. Ma trận sparse và FP-Growth\nNgưỡng ban đầu: support≥0,01; confidence≥0,30; lift>1; max_len=3. Không tự hạ ngưỡng khi ít luật."),
        code("""from src.mining.association_rules import run_association_rules
summary = run_association_rules(ROOT, min_support=.01, min_confidence=.30, min_lift=1., max_len=3)
display(summary)
itemsets = pd.read_csv(ROOT / 'outputs/frequent_itemsets.csv')
display(itemsets.head(15))"""),
        md("## 3. Luật và chỉ số\nSupport(A→B)=P(A∪B); confidence=P(B|A); lift=P(B|A)/P(B). Lift>1 không chứng minh nhân quả."),
        code("""rules = pd.read_csv(ROOT / 'outputs/association_rules.csv')
display(rules.head(20))
display(Image(filename=str(ROOT / 'reports/figures/dm_05_association_rules.png')))"""),
        md("## 4. Minh họa số giỏ và ứng dụng\nCSV lưu mã/tên dưới dạng JSON array để tránh nhầm dấu phân cách. Khi vế trái có nhiều mã thì phải có đủ các mã đó."),
        code("""examples = pd.read_csv(ROOT / 'outputs/rule_application_examples.csv')
for side in ['antecedent_names', 'consequent_names']:
    examples[side] = examples[side].map(lambda value: ', '.join(json.loads(value)))
display(examples[['antecedent_names', 'consequent_names', 'support_early', 'confidence_early', 'lift_early', 'support_later', 'confidence_later', 'lift_later', 'action', 'evaluation_kpi']])"""),
        md("## 5. Giới hạn và hướng ứng dụng\nCác luật có thể gợi ý nhóm sản phẩm bán kèm; cần kiểm tra tồn kho, lợi nhuận và thử nghiệm trước khi áp dụng. Muốn đánh giá dự báo cần khai phá trên train và kiểm tra giai đoạn sau. Xem báo cáo để đọc các ví dụ dựa trên dữ liệu thật."),
        code("""from IPython.display import Markdown
report = ROOT / 'reports/behavior_mining.md'
if report.exists():
    section = report.read_text(encoding='utf-8').split('### Ví dụ ứng dụng từ luật thực tế')[1].split('## 6.')[0]
    display(Markdown(section))
else:
    print('Run python -m src.mining.run_behavior_mining to generate the report.')"""),
    ]
    clustering.extend([
        md("## 7. Độ ổn định qua nhiều seed\nLặp lại k=2–8 chỉ trên train; đổi cả khởi tạo và mẫu Silhouette. ARI đối chiếu với mô hình đã chốt, không phụ thuộc số thứ tự cụm. Không thay mô hình chính theo kết quả test."),
        code("""display(pd.read_csv(ROOT / 'outputs/cluster_stability_summary.csv'))
display(pd.read_csv(ROOT / 'outputs/cluster_stability_runs.csv'))
display(pd.read_csv(ROOT / 'outputs/segment_actions.csv'))"""),
    ])
    association.extend([
        md("## 6. Đánh giá luật theo thời gian\nHọc một bộ luật riêng trước 2011-06-01 và cố định để đánh giá sau mốc này. Không chọn luật hay ngưỡng theo kết quả tương lai. Những luật không còn xuất hiện vẫn được giữ để đánh giá."),
        code("""temporal = pd.read_csv(ROOT / 'outputs/association_rules_temporal.csv')
display(temporal.head(15))
display(temporal['retains_thresholds'].value_counts().rename('rules').to_frame())
display(pd.read_csv(ROOT / 'outputs/association_threshold_sensitivity.csv'))
display(json.loads((ROOT / 'reports/robustness_summary.json').read_text(encoding='utf-8')))"""),
    ])
    for name, cells in (("03_clustering.ipynb", clustering), ("04_association_rules.ipynb", association)):
        notebook = nbformat.v4.new_notebook(cells=cells)
        notebook.metadata.kernelspec = {"display_name": "Python (Behavior Mining)", "language": "python", "name": "python3"}
        notebook.metadata.language_info = {"name": "python", "version": sys.version.split()[0]}
        path = root / "notebooks" / name
        nbformat.write(notebook, path)
        if execute:
            # Use current .venv, without registering a system-wide kernelspec.
            km = KernelManager(kernel_name="python3")
            km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
            client = NotebookClient(notebook, km=km, timeout=600,
                                    resources={"metadata": {"path": str(root)}})
            try:
                client.execute(cleanup_kc=True)
            finally:
                nbformat.write(notebook, path)
        print(f"{'Executed' if execute else 'Built'}: {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute:
        # Keep runtime/cache within the workspace, including in restricted shells.
        runtime = args.root / ".venv" / "tv3-runtime"
        runtime.mkdir(parents=True, exist_ok=True)
        os.environ["JUPYTER_RUNTIME_DIR"] = str(runtime.resolve())
        os.environ["IPYTHONDIR"] = str((runtime / "ipython").resolve())
        os.environ["MPLCONFIGDIR"] = str((runtime / "matplotlib").resolve())
    build_notebooks(args.root, args.execute)


if __name__ == "__main__":
    main()
