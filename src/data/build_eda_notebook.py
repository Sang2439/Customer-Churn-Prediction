"""Create the TV1 analysis notebook (execution is a separate explicit command)."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Build a readable Vietnamese notebook with reproducible code cells."""
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(dedent(text).strip()))

    md("""
    # 1. Giới thiệu dự án (Project Introduction)
    **Customer Churn Prediction & Customer Behavior Mining — TV1: Data Engineer.**
    Notebook phân tích dữ liệu giao dịch thực tế sau preprocessing; không tạo đặc trưng,
    nhãn churn hoặc mô hình. Mỗi dòng là một mặt hàng trên hóa đơn.
    """)
    md("""
    ## 2. Bối cảnh kinh doanh (Business Context)
    Mục tiêu là hiểu chất lượng dữ liệu và hành vi mua lại để bàn giao cho các module sau.
    Không mua trong một kỳ chỉ là trạng thái quan sát, không chứng minh khách rời bỏ vĩnh viễn.
    Quy ước 90 ngày lịch sử/30 ngày tương lai của nhóm do TV2 triển khai, không thay đổi tại đây.
    """)
    md("""
    ## 3. Tổng quan dataset (Dataset Overview)
    Nguồn: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
    Đối chiếu [cẩm nang đồ án](https://sang2439.github.io/DataminingWeb/).
    Workbook gồm hai năm giao dịch, có hóa đơn nhiều mặt hàng và nhiều khách mua buôn.
    Quy mô và thời gian bên dưới được lấy từ dữ liệu, không lấy từ con số tham khảo.
    """)
    md("""
    ## 4. Môi trường và nạp dữ liệu (Environment and Data Loading)
    Chạy notebook bằng kernel Python thuộc `.venv` đã cài dependency. Chỉ đọc Parquet và
    báo cáo profiling; không đọc lại Excel hay thay đổi dữ liệu raw.
    """)
    code("""
    from pathlib import Path
    import sys, json
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from IPython.display import display, Markdown

    ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
                if (p / 'src/data/preprocessing.py').is_file())
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.data.preprocessing import (validate_processed_data, describe_numeric,
                                         frame_summary, environment_versions, return_anomalies)
    from src.data.eda_report import write_report, markdown_table
    transactions = pd.read_parquet(ROOT / 'data/processed/transactions.parquet')
    returns = pd.read_parquet(ROOT / 'data/processed/returns.parquet')
    quality = json.loads((ROOT / 'reports/data_quality.json').read_text(encoding='utf-8'))
    cleaning_log = pd.read_csv(ROOT / 'reports/cleaning_log.csv')
    FIGURES = ROOT / 'reports/figures'
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style='whitegrid', palette='deep', font_scale=0.95)
    plt.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 180})
    tables, figure_notes, findings = {}, {}, []

    def save_figure(fig, name):
        fig.savefig(FIGURES / name, dpi=180, bbox_inches='tight')
        plt.show()
        plt.close(fig)

    def note(name, text):
        figure_notes[name] = text
        display(Markdown(text))

    display(pd.DataFrame([{'sheet': s['name'], 'rows': s['rows'], 'columns': len(s['columns'])}
                          for s in quality['raw']['sheets']]))
    display(pd.Series(environment_versions(), name='Version').to_frame())
    display(transactions.head())
    """)
    md("""
    ## 5. Chất lượng dữ liệu raw (Raw Data Quality)
    Số lỗi độc lập có thể chồng lấn. Missing gồm null, chuỗi rỗng và token thiếu đã công bố.
    Bảng consistency mô tả xung đột cần xem xét, không tự kết luận mọi khác biệt là lỗi.
    """)
    code("""
    missing = pd.DataFrame(quality['raw']['missing']).T
    display(missing[['count', 'rate', 'native_nulls', 'empty_or_whitespace']])
    display(pd.Series(quality['raw']['duplicates'], name='Duplicates'))
    display(pd.Series(quality['raw']['invalid'], name='Raw issues'))
    display(pd.DataFrame({key: {'groups': item['groups']}
                          for key, item in quality['raw']['consistency'].items()}).T)
    special_codes = pd.DataFrame(quality['raw']['special_products']['observed_unusual_codes'])
    display(special_codes)
    fig, ax = plt.subplots(figsize=(10, 4))
    (missing['rate'].astype(float).mul(100)).plot.bar(ax=ax, color='#3976af')
    ax.set(title='Raw missing values by field', xlabel='Raw field', ylabel='Missing rows (%)')
    ax.tick_params(axis='x', rotation=30)
    save_figure(fig, '01_missing_values.png')
    n_missing = int(missing.loc['Customer ID', 'count'])
    note('01_missing_values.png', f'Customer ID thiếu ở **{n_missing:,} dòng ({n_missing/quality["raw"]["rows"]:.2%})**. '
         'Không suy đoán ID; việc loại giao dịch mua không định danh làm giảm phạm vi quan sát hành vi cá nhân.')
    """)
    md("""
    ## 6. Tóm tắt làm sạch (Data Cleaning Summary)
    Phép đối soát dùng các nhóm loại trừ nhau. Dòng returns được tách trước các điều kiện
    mua dương, vì vậy vẫn giữ các sự kiện thiếu customer_id và giá hữu hạn bất thường.
    """)
    code("""
    reconciliation = quality['cleaning']['reconciliation']
    display(cleaning_log)
    display(pd.Series(reconciliation, name='Row reconciliation'))
    stages = pd.Series({'Raw': reconciliation['raw_rows'],
                        'Duplicates': reconciliation['duplicate_rows_removed'],
                        'Rejected': reconciliation['rejected_rows'],
                        'Purchases': reconciliation['purchase_rows'],
                        'Return events': reconciliation['return_rows']})
    fig, ax = plt.subplots(figsize=(9, 4))
    stages.plot.bar(ax=ax, color=['#6b7a8a', '#ad6a4c', '#c26464', '#3976af', '#d09b3d'])
    ax.set(title='Cleaning partition: raw = duplicates + rejected + purchases + returns',
           xlabel='Mutually exclusive destinations (except Raw total)', ylabel='Line items')
    ax.tick_params(axis='x', rotation=0)
    save_figure(fig, '02_cleaning_summary.png')
    note('02_cleaning_summary.png', f'Đối soát: **{stages["Raw"]:,} = {stages["Duplicates"]:,} + '
         f'{stages["Rejected"]:,} + {stages["Purchases"]:,} + {stages["Return events"]:,}**. '
         f'Tỷ lệ giữ giao dịch mua là {quality["cleaning"]["purchase_retention_rate"]:.2%}; '
         'tỷ lệ này tính theo dòng mặt hàng, không phải tỷ lệ giữ khách.')
    """)
    md("""
    ## 7. Xác thực dữ liệu processed (Processed Data Validation)
    Kiểm tra schema, kiểu dữ liệu và ràng buộc bằng cùng hàm đã dùng trước/sau xuất Parquet.
    Đối chiếu chữ ký nội dung, số dòng và tổng tiền với data_quality.json.
    """)
    code("""
    validate_processed_data(transactions)
    validate_processed_data(returns, returns=True)
    for name, frame in [('transactions', transactions), ('returns', returns)]:
        summary = frame_summary(frame)
        for key in ['rows', 'columns', 'dtypes', 'cardinality', 'missing', 'duplicates',
                    'date_min', 'date_max', 'content_sha256']:
            assert summary[key] == quality[name][key], (name, key)
        assert np.isclose(summary['total_amount_gbp'], quality[name]['total_amount_gbp'], rtol=1e-12)
    assert reconciliation['balanced']
    print('PASS: processed contract, reconciliation, content fingerprints and quality report agree.')
    """)
    md("""
    ## 8. Thống kê mô tả (Descriptive Statistics)
    Tổng hợp ở cấp dòng mặt hàng và cấp hóa đơn. Trước khi nhóm hóa đơn, kiểm tra khách hàng
    và thời điểm. Dùng khóa (customer_id, invoice_id) khi có xung đột khách; thời điểm đơn
    trong EDA là thời điểm sớm nhất trên các dòng. Dữ liệu bàn giao vẫn giữ nguyên thời điểm.
    """)
    code("""
    invoice_customer_counts = transactions.groupby('invoice_id').customer_id.nunique()
    invoice_time_counts = transactions.groupby('invoice_id').invoice_date.nunique()
    customer_conflicts = int(invoice_customer_counts.gt(1).sum())
    time_conflicts = int(invoice_time_counts.gt(1).sum())
    order_keys = ['customer_id', 'invoice_id']
    orders = transactions.groupby(order_keys, as_index=False).agg(
        invoice_date=('invoice_date', 'min'), amount=('total_amount', 'sum'))
    display(pd.DataFrame({col: describe_numeric(transactions[col])
                          for col in ['quantity', 'unit_price', 'total_amount']}).T)
    display(pd.Series({'invoice_customer_conflicts': customer_conflicts,
                       'invoice_time_conflicts': time_conflicts,
                       'distinct_invoice_ids': transactions.invoice_id.nunique(),
                       'distinct_customer_invoice_keys': len(orders)}))
    tables['invoice_consistency'] = {'customer_conflicts': customer_conflicts, 'time_conflicts': time_conflicts,
                                      'order_key': order_keys, 'order_count': len(orders),
                                      'distinct_invoice_ids': int(transactions.invoice_id.nunique())}
    """)
    md("""
    ## 9. Phân tích giá trị mua (Revenue Analysis)
    Gross purchase amount chỉ gồm các giao dịch mua định danh, hợp lệ và sau loại mã phi
    hàng hóa đã xác nhận. Không phải doanh thu ròng toàn doanh nghiệp. Tháng đầu/cuối có
    thể chỉ được quan sát một phần; không suy diễn mức giảm cuối kỳ thành hành vi rời bỏ.
    """)
    code("""
    gross = float(transactions.total_amount.sum())
    distinct_invoices = int(transactions.invoice_id.nunique())
    aov = gross / distinct_invoices if not customer_conflicts else gross / len(orders)
    monthly = transactions.assign(month=transactions.invoice_date.dt.to_period('M').astype(str)).groupby('month').agg(
        purchase_amount_gbp=('total_amount', 'sum'), active_customers=('customer_id', 'nunique'))
    order_monthly = orders.assign(month=orders.invoice_date.dt.to_period('M').astype(str)).groupby('month').size()
    monthly['orders'] = order_monthly.reindex(monthly.index, fill_value=0)
    monthly['observed_purchase_days'] = transactions.assign(
        month=transactions.invoice_date.dt.to_period('M').astype(str),
        day=transactions.invoice_date.dt.normalize()).groupby('month').day.nunique()
    display(monthly)
    tables['monthly'] = monthly.reset_index().to_dict('records')
    tables['revenue'] = {'gross_purchase_amount_gbp': gross, 'average_order_value_gbp': aov,
                         'aov_denominator': len(orders) if customer_conflicts else distinct_invoices,
                         'aov_definition': 'customer/invoice keys' if customer_conflicts else 'distinct invoice_id'}
    fig, ax = plt.subplots(figsize=(12, 4))
    monthly.purchase_amount_gbp.plot.bar(ax=ax, color='#3976af')
    ax.patches[-1].set_hatch('///')
    ax.set(title='Monthly gross purchase amount (last month partially observed)', xlabel='Month', ylabel='GBP')
    ax.tick_params(axis='x', rotation=60)
    save_figure(fig, '03_monthly_revenue.png')
    peak_month = str(monthly.purchase_amount_gbp.idxmax())
    note('03_monthly_revenue.png', f'Tổng giá trị mua là **{gross:,.2f} GBP**, AOV là **{aov:,.2f} GBP**. '
         f'Tháng có tổng mua lớn nhất là {peak_month}: {monthly.loc[peak_month, "purchase_amount_gbp"]:,.2f} GBP. '
         f'Dữ liệu kết thúc ở {transactions.invoice_date.max():%d/%m/%Y}; tháng cuối không đủ tháng. '
         'Đỉnh quan sát có thể phù hợp mùa mua sắm cuối năm, nhưng không xác lập quan hệ nhân quả.')
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly.index, monthly.active_customers, marker='o', color='#3976af', label='Identified customers')
    ax.plot(monthly.index[-1], monthly.active_customers.iloc[-1], marker='s', color='#d09b3d', label='Partial final month')
    ax.set(title='Monthly active identified customers', xlabel='Month', ylabel='Distinct customers')
    ax.tick_params(axis='x', rotation=60)
    ax.legend()
    save_figure(fig, '04_monthly_active_customers.png')
    note('04_monthly_active_customers.png', f'Số khách hoạt động theo tháng nằm trong khoảng '
         f'**{monthly.active_customers.min():,}–{monthly.active_customers.max():,}**. '
         'Một khách có thể xuất hiện trong nhiều tháng; không cộng số khách tháng để suy ra tổng khách duy nhất.')
    """)
    md("""
    ## 10. Phân tích quốc gia (Country Analysis)
    Quốc gia là trường giao dịch, không chứng minh quốc tịch khách hàng. Khách ở nhiều quốc
    gia có thể được đếm ở nhiều nhóm; các tổng số khách theo nước không nhất thiết cộng được.
    """)
    code("""
    countries = transactions.groupby('country', dropna=False).agg(
        purchase_amount_gbp=('total_amount', 'sum'), customers=('customer_id', 'nunique'),
        invoices=('invoice_id', 'nunique')).sort_values('purchase_amount_gbp', ascending=False)
    display(countries.head(10))
    tables['countries'] = countries.reset_index().to_dict('records')
    top_country = str(countries.index[0])
    top_country_share = float(countries.purchase_amount_gbp.iloc[0] / gross)
    fig, ax = plt.subplots(figsize=(10, 5))
    countries.purchase_amount_gbp.head(10).sort_values().plot.barh(ax=ax, color='#3976af')
    ax.set(title='Top 10 countries by gross purchase amount', xlabel='GBP', ylabel='Country field')
    save_figure(fig, '05_top_countries_by_revenue.png')
    note('05_top_countries_by_revenue.png', f'**{top_country} chiếm {top_country_share:.2%}** tổng giá trị mua sạch. '
         'Hành vi toàn tập vì vậy chịu ảnh hưởng lớn từ thị trường này; chưa thể khái quát cho mọi thị trường.')
    """)
    md("""
    ## 11. Phân tích sản phẩm (Product Analysis)
    Nhóm theo product_id; tên hiển thị dùng tên phổ biến nhất toàn kỳ chỉ để EDA. Không ghi
    ngược tên vào lịch sử. Tỷ lệ mua lại theo sản phẩm được mô tả cho mã có ít nhất 20 khách.
    """)
    code("""
    product_orders = transactions[['customer_id', 'product_id', 'invoice_id']].drop_duplicates()
    pair_counts = product_orders.groupby(['customer_id', 'product_id']).size()
    products = transactions.groupby('product_id').agg(quantity=('quantity', 'sum'),
        purchase_amount_gbp=('total_amount', 'sum'), customers=('customer_id', 'nunique'),
        invoices=('invoice_id', 'nunique'))
    repeat_by_product = pair_counts.ge(2).groupby(level='product_id').sum()
    products['repeat_customers'] = repeat_by_product.reindex(products.index, fill_value=0)
    products['repeat_customer_rate'] = products.repeat_customers / products.customers
    name_counts = transactions.dropna(subset=['product_name']).groupby(['product_id', 'product_name']).size().rename('count').reset_index()
    display_names = name_counts.sort_values(['product_id', 'count', 'product_name'], ascending=[True, False, True]).drop_duplicates('product_id').set_index('product_id').product_name
    products['display_name'] = display_names.reindex(products.index)
    display(products.nlargest(10, 'quantity'))
    display(products.nlargest(10, 'purchase_amount_gbp'))
    display(products[products.customers.ge(20)].nlargest(10, 'repeat_customer_rate'))
    tables['products'] = products.reset_index().to_dict('records')
    for metric, filename, title, unit in [
        ('quantity', '06_top_products_by_quantity.png', 'Top 10 products by purchased quantity', 'Units'),
        ('purchase_amount_gbp', '07_top_products_by_revenue.png', 'Top 10 products by gross purchase amount', 'GBP')]:
        top = products.nlargest(10, metric).sort_values(metric)
        labels = [f'{pid} | {str(row.display_name)[:36] if pd.notna(row.display_name) else pid}' for pid, row in top.iterrows()]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.barh(labels, top[metric], color='#3976af')
        ax.set(title=title, xlabel=unit, ylabel='Product ID | observed name')
        save_figure(fig, filename)
        leading = str(products[metric].idxmax())
        note(filename, f'Mã **{leading}** đứng đầu theo {unit}: **{products.loc[leading, metric]:,.2f}**; '
             f'được {products.loc[leading, "customers"]:,} khách mua trong {products.loc[leading, "invoices"]:,} hóa đơn. '
             'Thứ hạng theo số lượng và giá trị phản ánh hai khía cạnh khác nhau, không phải mức rủi ro churn sản phẩm.')
    """)
    md("""
    ## 12. Tần suất mua của khách (Customer Purchase Frequency)
    Frequency = số invoice_id khác nhau của mỗi customer_id, không phải số dòng mặt hàng.
    Bảng mô tả chỉ ở trong notebook, không xuất thành feature dataset.
    """)
    code("""
    frequency = transactions.groupby('customer_id').invoice_id.nunique()
    single = int(frequency.eq(1).sum())
    repeat = int(frequency.ge(2).sum())
    repeat_rate = repeat / len(frequency)
    tables['purchase_frequency'] = {'customers': len(frequency), 'single_invoice_customers': single,
                                    'repeat_customers': repeat, 'repeat_rate': repeat_rate,
                                    'distribution': describe_numeric(frequency)}
    display(pd.Series(tables['purchase_frequency']))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(np.log10(frequency), bins=40, color='#3976af', edgecolor='white')
    ax.set(title='Distinct purchase invoices per customer (log10 display)',
           xlabel='log10(distinct invoices)', ylabel='Customers')
    save_figure(fig, '08_customer_purchase_frequency.png')
    note('08_customer_purchase_frequency.png', f'Có **{single:,} khách chỉ một hóa đơn**, **{repeat:,} khách mua nhiều hóa đơn '
         f'({repeat_rate:.2%})**. Trung vị là {frequency.median():.0f} hóa đơn/khách. '
         'Tỷ lệ này dùng toàn kỳ quan sát, phụ thuộc thời điểm khách xuất hiện và chưa thể diễn giải là tỷ lệ giữ chân tương lai.')
    """)
    md("""
    ## 13. Khoảng cách mua (Purchase Gap Analysis)
    Thống kê chính dựa trên **các ngày mua khác nhau** của mỗi khách. Gộp các hóa đơn cùng
    ngày trước khi lấy diff; khách chỉ một ngày mua không được gán khoảng cách 0.
    Khoảng cách chỉ quan sát được với khách đã quay lại, không phải tỷ lệ churn.
    """)
    code("""
    purchase_days = orders.assign(purchase_day=orders.invoice_date.dt.normalize())[
        ['customer_id', 'purchase_day']].drop_duplicates().sort_values(['customer_id', 'purchase_day'])
    gaps = purchase_days.groupby('customer_id').purchase_day.diff().dt.days.dropna()
    assert gaps.gt(0).all()
    gap_bands = pd.Series({'<=30': float(gaps.le(30).mean()),
                           '(30,60]': float((gaps.gt(30) & gaps.le(60)).mean()),
                           '(60,90]': float((gaps.gt(60) & gaps.le(90)).mean()),
                           '>90': float(gaps.gt(90).mean())})
    gap_customers = int(purchase_days.groupby('customer_id').size().ge(2).sum())
    tables['purchase_gaps'] = {'distribution_days': describe_numeric(gaps),
                              'band_rates': gap_bands.to_dict(), 'eligible_customers': gap_customers}
    display(pd.Series(describe_numeric(gaps)))
    display(gap_bands.rename('Proportion of observed intervals'))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.hist(gaps, bins=70, color='#3976af', edgecolor='white')
    for boundary, color in [(30, '#ce6a4b'), (60, '#d09b3d'), (90, '#5a8764')]:
        ax.axvline(boundary, color=color, linestyle='--', label=f'{boundary} days')
    ax.set(title='Gaps between distinct purchase days (all observed intervals)', xlabel='Days', ylabel='Intervals')
    ax.legend()
    save_figure(fig, '09_purchase_gap_distribution.png')
    note('09_purchase_gap_distribution.png', f'Trên **{len(gaps):,} khoảng cách** từ {gap_customers:,} khách có ít nhất hai ngày mua, '
         f'trung vị là **{gaps.median():.1f} ngày**, P95 là **{gaps.quantile(.95):.1f} ngày**; '
         f'**{gaps.gt(30).mean():.2%} khoảng cách trên 30 ngày**. '
         'Một khoảng không mua 30 ngày có thể nằm trong chu kỳ mua quan sát; TV2 cần giữ nguyên định nghĩa nhãn của nhóm '
         'và phân biệt nhãn không mua trong kỳ với rời bỏ vĩnh viễn.')
    """)
    md("""
    ## 14. Hoàn trả, hủy và mua lại sản phẩm (Returns and Cancellation Analysis)
    Bổ sung mô tả cặp customer_id + product_id: đếm hóa đơn khác nhau và khoảng cách giữa
    ngày mua cùng mã. Không tạo snapshot, nhãn hay tập huấn luyện cấp sản phẩm.
    Returns gồm cả ứng viên điều chỉnh tồn kho; không đồng nhất với khoản hoàn tiền đã thanh toán.
    """)
    code("""
    product_days = transactions[['customer_id', 'product_id', 'invoice_date']].assign(
        purchase_day=transactions.invoice_date.dt.normalize()).drop(columns='invoice_date').drop_duplicates()
    product_days = product_days.sort_values(['customer_id', 'product_id', 'purchase_day'])
    product_gaps = product_days.groupby(['customer_id', 'product_id']).purchase_day.diff().dt.days.dropna()
    tables['product_repurchase'] = {'observed_pairs': len(pair_counts),
        'pairs_two_or_more_invoices': int(pair_counts.ge(2).sum()),
        'pairs_three_or_more_invoices': int(pair_counts.ge(3).sum()),
        'repeat_pair_rate': float(pair_counts.ge(2).mean()),
        'gap_days': describe_numeric(product_gaps), 'min_product_customers_for_rate_comparison': 20}
    display(pd.Series(tables['product_repurchase']))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.hist(product_gaps, bins=70, color='#3976af', edgecolor='white')
    for boundary in [30, 60, 90]:
        ax.axvline(boundary, linestyle='--', label=f'{boundary} days')
    ax.set(title='Repurchase gaps for the same customer and product', xlabel='Distinct purchase-day gap (days)', ylabel='Intervals')
    ax.legend()
    save_figure(fig, '10_product_repurchase_gap.png')
    note('10_product_repurchase_gap.png', f'Có **{len(pair_counts):,} cặp khách–sản phẩm**; '
         f'**{pair_counts.ge(2).sum():,} cặp ({pair_counts.ge(2).mean():.2%})** có ít nhất hai hóa đơn. '
         f'Trung vị khoảng cách mua cùng mã là **{product_gaps.median():.1f} ngày**. '
         'Khách không mua lại một sản phẩm vẫn có thể đang mua sản phẩm khác tại cửa hàng; hai trạng thái không đồng nghĩa.')

    cancelled = returns.invoice_id.str.upper().str.startswith('C', na=False)
    return_monthly = returns.assign(month=returns.invoice_date.dt.to_period('M').astype(str),
        negative_units=returns.quantity.where(returns.quantity.lt(0), 0)).groupby('month').agg(
        negative_units=('negative_units', 'sum'), signed_amount_gbp=('total_amount', 'sum'),
        event_rows=('invoice_id', 'size'))
    top_negative_products = returns[returns.quantity.lt(0)].groupby('product_id').quantity.sum().nsmallest(10)
    tables['returns'] = {'rows': len(returns), 'C_invoices': int(returns.loc[cancelled, 'invoice_id'].nunique()),
        'identified_customers': int(returns.customer_id.nunique()), 'anomalies': return_anomalies(returns),
        'signed_amount_gbp': float(returns.total_amount.sum()),
        'monthly': return_monthly.reset_index().to_dict('records'),
        'top_negative_products': top_negative_products.to_dict()}
    display(pd.Series(tables['returns']).drop(['monthly', 'top_negative_products']))
    display(return_monthly)
    display(top_negative_products)
    fig, ax = plt.subplots(figsize=(12, 4))
    return_monthly.negative_units.plot.bar(ax=ax, color='#d09b3d')
    ax.set(title='Monthly signed negative quantities in return/adjustment events', xlabel='Month', ylabel='Units (negative sign preserved)')
    ax.tick_params(axis='x', rotation=60)
    save_figure(fig, '11_monthly_returns.png')
    note('11_monthly_returns.png', f'Returns có **{len(returns):,} dòng**, gồm **{tables["returns"]["C_invoices"]:,} hóa đơn tiền tố C**, '
         f'và **{returns.customer_id.isna().sum():,} dòng thiếu khách hàng**. '
         f'Tổng giá trị có dấu là {returns.total_amount.sum():,.2f} GBP. '
         'Đây là tổng sự kiện hủy/điều chỉnh; không cộng vào lượt mua, không coi mọi dòng là một lần hủy và không tự ghép với hóa đơn gốc.')
    """)
    md("""
    ## 15. Phân tích ngoại lệ (Outlier Analysis)
    Xem IQR, percentile, histogram, boxplot và top giá trị cho sáu đại lượng. Thang log10
    chỉ dùng để vẽ; file clean không bị cắt ngọn, biến đổi hay loại top 1%.
    """)
    code("""
    spending = transactions.groupby('customer_id').total_amount.sum()
    outlier_series = {'Quantity (units)': transactions.quantity,
        'Unit price (GBP)': transactions.unit_price, 'Line amount (GBP)': transactions.total_amount,
        'Order amount (GBP)': orders.amount, 'Invoices/customer': frequency, 'Customer spending (GBP)': spending}
    tables['outliers'] = {name: describe_numeric(values) for name, values in outlier_series.items()}
    display(pd.DataFrame(tables['outliers']).T)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (name, values) in zip(axes.flat, outlier_series.items()):
        log_values = np.log10(values)
        ax.hist(log_values, bins=40, color='#3976af', edgecolor='white')
        ax.set_ylim(0, ax.get_ylim()[1] / 0.72)
        ax.set(title=name, xlabel='log10(value), display only', ylabel='Observations')
        inset = ax.inset_axes([0, 0.80, 1, 0.12])
        inset.boxplot(log_values, orientation='horizontal', showfliers=False, patch_artist=True,
                      boxprops={'facecolor': '#d09b3d'})
        inset.set_xlim(ax.get_xlim())
        inset.set_xticks([])
        inset.set_yticks([])
    fig.suptitle('Outliers retained: histograms and boxplots (log10 display; boxplot fliers hidden)', y=1.02)
    fig.tight_layout()
    save_figure(fig, '12_outlier_distributions.png')
    quantity_outliers = tables['outliers']['Quantity (units)']['outside_1_5_iqr']
    note('12_outlier_distributions.png', f'Có **{quantity_outliers:,} dòng quantity ngoài 1,5 IQR**; '
         f'quantity lớn nhất là **{transactions.quantity.max():,}**, đơn giá lớn nhất **{transactions.unit_price.max():,.2f} GBP**. '
         'Dữ liệu có thể chứa mua buôn; ngưỡng thống kê không đủ để kết luận bản ghi sai. '
         'Boxplot ẩn điểm ngoài râu để dễ đọc, histogram vẫn dùng toàn bộ dữ liệu và các điểm không bị xóa khỏi Parquet.')
    """)
    md("""
    ## 16. Phát hiện chính (Key Findings)
    Mỗi nhận xét gắn quan sát, bằng chứng, diễn giải, ảnh hưởng tới bài toán và giới hạn.
    Các tỷ lệ là mô tả lịch sử toàn kỳ, không được dùng trực tiếp làm feature tương lai.
    """)
    code("""
    findings = [
      ('Thiếu định danh giới hạn quan sát',
       f'{n_missing:,}/{quality["raw"]["rows"]:,} dòng thiếu Customer ID ({n_missing/quality["raw"]["rows"]:.2%}).',
       'Không thể gắn những dòng này vào lịch sử cá nhân một cách đáng tin cậy.',
       'TV2 dùng lịch sử định danh; TV5 phân biệt tổng mua sạch với doanh thu toàn doanh nghiệp.',
       'Không biết các dòng thiếu ID thuộc khách mới hay khách đã xuất hiện.'),
      ('Mua lại là hành vi phổ biến trong tập định danh',
       f'{repeat:,}/{len(frequency):,} khách có nhiều hóa đơn ({repeat_rate:.2%}); trung vị {frequency.median():.0f} hóa đơn.',
       'Nhiều khách có lịch sử đủ để khảo sát chu kỳ mua.',
       'Frequency phải đếm hóa đơn khác nhau thay vì dòng mặt hàng.',
       'Thời gian được quan sát của mỗi khách khác nhau; đây không phải tỷ lệ giữ chân.'),
      ('Chu kỳ mua vượt 30 ngày vẫn xuất hiện',
       f'Median gap {gaps.median():.1f} ngày; P95 {gaps.quantile(.95):.1f} ngày; {gaps.gt(30).mean():.2%} khoảng cách >30 ngày.',
       'Không mua 30 ngày có thể xảy ra trước một lần mua lại quan sát được.',
       'TV2 diễn giải thận trọng nhãn không mua trong kỳ và giữ quy ước 90/30 của nhóm.',
       'Chỉ đo được khoảng cách hoàn tất ở khách đã mua lại; bị giới hạn biên quan sát.'),
      ('Thị trường tập trung', f'{top_country} đóng góp {top_country_share:.2%} tổng giá trị mua sạch.',
       'Thống kê tổng thể chịu trọng số lớn từ thị trường chính.',
       'Khi diễn giải kết quả các module sau cần xem phạm vi thị trường.',
       'Country không phải bằng chứng về quốc tịch hay nguyên nhân hành vi.'),
      ('Giá trị mua có đỉnh theo thời gian',
       f'{peak_month} có giá trị lớn nhất {monthly.loc[peak_month, "purchase_amount_gbp"]:,.2f} GBP; tổng kỳ {gross:,.2f} GBP.',
       'Có biến động thời gian cần tính đến khi đọc hành vi.',
       'TV2 tránh dùng thống kê toàn kỳ cho một thời điểm quá khứ.',
       'Chỉ khoảng hai năm dữ liệu; kỳ cuối chưa đủ tháng, không xác lập nguyên nhân hay mùa vụ bền vững.'),
      ('Mua lại sản phẩm khác với quay lại cửa hàng',
       f'{pair_counts.ge(2).sum():,}/{len(pair_counts):,} cặp khách–sản phẩm có >=2 hóa đơn ({pair_counts.ge(2).mean():.2%}); median gap cùng mã {product_gaps.median():.1f} ngày.',
       'Khách có thể đổi sản phẩm mà vẫn tiếp tục mua tại cửa hàng.',
       'TV3 giữ đúng khóa sản phẩm khi phân tích hành vi.',
       'Không tạo nhãn churn cấp sản phẩm; mặt hàng có thể hết hàng nhưng không có lịch sử tồn kho đầy đủ.'),
      ('Returns gồm nhiều loại sự kiện',
       f'{len(returns):,} dòng; {tables["returns"]["C_invoices"]:,} hóa đơn C; {returns.customer_id.isna().sum():,} dòng thiếu ID; {tables["returns"]["anomalies"]["non_C_negative_quantity"]:,} dòng âm không có C.',
       'Một số dòng có thể là điều chỉnh, không phải đơn mua mới hoặc khoản hoàn tiền đã thanh toán.',
       'TV2 cần định nghĩa hóa đơn hủy thực sự trước khi tính cancel_count và loại ID thiếu.',
       'Không có khóa đáng tin cậy để ghép tất cả với hóa đơn gốc.'),
      ('Ngoại lệ cần giữ để bảo toàn hành vi',
       f'{quantity_outliers:,} quantity ngoài 1,5 IQR; max {transactions.quantity.max():,}; max dòng mua {transactions.total_amount.max():,.2f} GBP.',
       'Giá trị cao có thể phù hợp hành vi mua buôn.',
       'Bàn giao giao dịch gốc hợp lệ; không scale/cap trong preprocessing.',
       'Ngưỡng IQR chỉ là cờ thống kê; không có xác nhận từng giao dịch từ doanh nghiệp.'),
    ]
    for title, evidence, interpretation, implication, limitation in findings:
        display(Markdown(f'### {title}\\n**Observation / Evidence:** {evidence}\\n\\n'
                         f'**Interpretation:** {interpretation}\\n\\n**Implication:** {implication}\\n\\n**Limitation:** {limitation}'))
    """)
    md("""
    ## 17. Giới hạn (Limitations)
    Không có nhãn churn, thông tin đối thủ, mức hài lòng hoặc lịch sử tồn kho đầy đủ.
    Không thể khẳng định churn vĩnh viễn. Missing ID giới hạn quan sát; loại trùng hoàn toàn
    là giả định vì không có line_item_id. Không ghép được mọi hoàn trả với đơn gốc.
    Các khoảng cách hoàn tất thiên về khách đã quay lại; kỳ cuối bị cắt theo ngày kết thúc.
    Giá trị mua sạch và tổng sự kiện hoàn trả khác phạm vi, không trừ hai tổng để gọi là doanh thu ròng.
    """)
    md("""
    ## 18. Bàn giao dữ liệu (Data Handover Summary)
    TV2: hai file giao dịch, schema và caveat về tần suất/hoàn trả/leakage.
    TV3: transactions, quan hệ invoice–product và danh sách mã đặc biệt.
    TV5: Parquet, báo cáo, PNG, quality JSON và dependency thực tế.
    Cell cuối sinh báo cáo tiếng Việt và thống kê EDA tổng hợp, không xuất feature dataset.
    """)
    code("""
    tables['figure_notes'] = figure_notes
    tables['findings'] = [dict(zip(['title', 'evidence', 'interpretation', 'implication', 'limitation'], item))
                          for item in findings]
    tables['notebook_validation'] = {'processed_matches_quality_json': True,
                                      'figures_created': sorted(figure_notes),
                                      'figures_exist': all((FIGURES / name).is_file() for name in figure_notes)}
    assert tables['notebook_validation']['figures_exist']
    # Only aggregated descriptive outputs: no customer feature/snapshot/label tables.
    (ROOT / 'reports/eda_tables.json').write_text(
        json.dumps(tables, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    write_report(ROOT, transactions, returns, quality, cleaning_log, tables)
    display(Markdown('**Đã sinh báo cáo:** `reports/eda.md`; thống kê tổng hợp: `reports/eda_tables.json`.'))
    """)
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"display_name": "Python (TV1 local .venv)", "language": "python", "name": "tv1-local"}
    notebook.metadata.language_info = {"name": "python", "version": "3.12"}
    nbf.validate(notebook)
    output = ROOT / "notebooks/01_eda.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, output)
    print(output)


if __name__ == "__main__":
    main()
