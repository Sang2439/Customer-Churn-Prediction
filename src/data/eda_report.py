"""Render the Vietnamese TV1 report from verified data and descriptive outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import pandas as pd

from .preprocessing import COLUMN_MAP, OUTPUT_COLUMNS, environment_versions


def markdown_table(frame: pd.DataFrame, index: bool = False) -> str:
    """Small Markdown table renderer without an optional tabulate dependency."""
    data = frame.reset_index() if index else frame

    def fmt(value: Any) -> str:
        if isinstance(value, (list, dict)):
            text = json.dumps(value, ensure_ascii=False)
        elif pd.isna(value):
            text = "null"
        elif isinstance(value, float):
            text = f"{value:,.6f}".rstrip("0").rstrip(".")
        elif isinstance(value, int):
            text = f"{value:,}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(str, data.columns)) + " |",
             "| " + " | ".join(["---"] * len(data.columns)) + " |"]
    lines.extend("| " + " | ".join(fmt(value) for value in row) + " |"
                 for row in data.itertuples(index=False, name=None))
    return "\n".join(lines)


def test_summary(root: Path) -> dict[str, Any]:
    """Read actual JUnit results instead of claiming unexecuted tests passed."""
    path = root / "reports/test_results.xml"
    if not path.is_file():
        return {"status": "NOT RUN"}
    document = ET.parse(path).getroot()
    cases = document.findall(".//testcase")
    failed = sum(case.find("failure") is not None or case.find("error") is not None for case in cases)
    skipped = sum(case.find("skipped") is not None for case in cases)
    return {"total": len(cases), "passed": len(cases) - failed - skipped, "failed": failed, "skipped": skipped}


def write_report(root: Path, transactions: pd.DataFrame, returns: pd.DataFrame,
                 quality: dict[str, Any], cleaning_log: pd.DataFrame,
                 tables: dict[str, Any]) -> Path:
    """Write all fourteen requested sections with data-driven tables and findings."""
    q, raw, cleaning = quality, quality["raw"], quality["cleaning"]
    r = cleaning["reconciliation"]
    output: list[str] = []

    def section(title: str, text: str) -> None:
        output.extend([f"## {title}", text.strip(), ""])

    def table(data: Any, index: bool = False) -> str:
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        return markdown_table(frame, index=index)

    output.extend(["# Báo cáo tiền xử lý dữ liệu và phân tích khám phá — TV1", "",
                   "**Đề tài:** Customer Churn Prediction & Customer Behavior Mining.  ",
                   "**Phạm vi:** DE-01–DE-05; mọi thống kê thực nghiệm tính từ workbook và artifacts trong workspace.", ""])
    section("1. Giới thiệu", """
Bài toán chung là khảo sát hành vi mua và khả năng khách không quay lại trong một kỳ quan sát.
Module TV1 chịu trách nhiệm dữ liệu đầu vào, làm sạch, xác thực, EDA và bàn giao.
Chất lượng định danh, hóa đơn và thời gian quyết định tính đúng của lịch sử khách hàng và
giỏ hàng. Báo cáo này không triển khai feature engineering, nhãn churn hay thuật toán khai phá/học máy.
""")
    meanings = ["Mã hóa đơn", "Mã mặt hàng", "Tên mặt hàng", "Số đơn vị có dấu",
                "Thời điểm ghi nhận", "Đơn giá GBP", "Mã khách hàng", "Trường quốc gia của giao dịch"]
    section("2. Mô tả Dataset", f"""
Nguồn gốc: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
Chen (2012), DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D).
UCI mô tả dữ liệu của doanh nghiệp bán lẻ trực tuyến tại Anh, có nhiều khách mua buôn.
Không tải lại dữ liệu; đầu vào thực tế là `data/raw/online_retail_II.xlsx`.

Đơn vị quan sát là **một dòng mặt hàng trên hóa đơn**, không phải một đơn hàng hay một khách hàng.
Workbook thực tế có **{raw['rows']:,} dòng, {raw['columns']} cột, {raw['sheet_count']} sheet**;
thời gian **{raw['date_min']} đến {raw['date_max']}** (không có timezone).

{table([{'Sheet': s['name'], 'Rows': s['rows'], 'Columns': len(s['columns']), 'Exact duplicates within sheet': s['duplicates']} for s in raw['sheets']])}

{table([{'Raw column': col, 'Ý nghĩa': meaning, 'Contract': COLUMN_MAP[col]} for col, meaning in zip(COLUMN_MAP, meanings)])}

File raw: {q['files']['raw']['bytes']:,} byte = {q['files']['raw']['MB']:.6f} MB = {q['files']['raw']['MiB']:.6f} MiB.
RAM DataFrame raw: {raw['memory_bytes']:,} byte. Kiểu dữ liệu raw: `{json.dumps(raw['dtypes'], ensure_ascii=False)}`.
MB dùng 10^6 byte; MiB dùng 2^20 byte.
""")
    section("3. Data Understanding", """
Một khách có thể có nhiều hóa đơn; mỗi hóa đơn chứa nhiều dòng sản phẩm và có thể lặp mã sản phẩm.
Một sản phẩm có thể mang nhiều mô tả theo thời gian. Vì vậy không xóa trùng theo invoice_id hay
invoice_id + product_id. Tiền tố C/c biểu thị hủy theo quy ước UCI; quantity âm còn có thể là
điều chỉnh tồn kho. Không coi mọi số âm là một lần trả hàng thực tế, không dùng sự kiện hủy như lượt mua mới.
Không có nhãn churn trực tiếp, nguyên nhân rời bỏ hay khóa nối mọi hoàn trả về đơn gốc.
""")
    missing = pd.DataFrame(raw["missing"]).T.reset_index(names="Raw column")
    missing["Missing (%)"] = missing["rate"].astype(float) * 100
    consistency = [{"Kiểm tra": key, "Nhóm có nhiều giá trị": value["groups"]}
                   for key, value in raw["consistency"].items()]
    special = pd.DataFrame(raw["special_products"]["observed_unusual_codes"])
    section("4. Data Quality Assessment", f"""
### Missing values

{table(missing[['Raw column', 'count', 'Missing (%)', 'native_nulls', 'empty_or_whitespace', 'nonstandard_tokens']])}

Null gốc, chuỗi trắng và các token thiếu như nan/None/null được thống kê riêng.
Đọc Excel với `keep_default_na=False` để tránh làm mất dấu vết chuỗi biểu diễn missing.

### Duplicate records

{table([{'Metric': key, 'Value': value} for key, value in raw['duplicates'].items()])}

`total` là số dòng thừa theo `duplicated(keep='first')` trên tám trường gốc.
`cross_sheet_excess = total - tổng duplicates nội bộ`; đây là phần trùng phát sinh khi kết hợp sheet,
không phải số cặp giao dịch trùng. Sau chuẩn hóa có thêm {r['normalized_duplicates_removed']:,} dòng trùng.

### Giá trị bất thường (độc lập, có thể chồng lấn)

{table([{'Issue': key, 'Raw rows': value} for key, value in raw['invalid'].items()])}

{table(pd.DataFrame(raw['numeric']).T, index=True)}

### Consistency

{table(consistency)}

Các ví dụ xung đột thực tế được lưu trong `data_quality.json: raw.consistency.*.examples`.
Nhiều mô tả sản phẩm có thể do đổi tên; khách có thể giao dịch từ nhiều quốc gia.
Không tự gộp mã khách, sửa tên hay xóa toàn bộ các nhóm này.

### Mã mặt hàng đặc biệt

Có {raw['special_products']['codes_with_letters_rows']:,} dòng có mã chứa chữ,
{raw['special_products']['codes_with_special_characters_rows']:,} dòng có ký tự đặc biệt.
Bảng dưới khảo sát mã ngoài dạng 5 chữ số + hậu tố chữ và mã thuộc danh sách kiểm tra công khai.

{table(special[['product_id', 'names', 'rows', 'signed_amount_gbp', 'confirmed_non_merchandise']])}

Tên thực tế là bằng chứng phân loại, không suy luận từ việc mã có chữ.
`PADS` có mô tả mặt hàng nên được giữ. Các voucher có mô tả xác nhận, phí, chiết khấu,
manual và adjustment nằm trong chính sách phi hàng hóa; mã chưa đủ bằng chứng vẫn giữ và cần nhóm xem xét.
Outlier chi tiết xem mục 8; IQR chỉ là ngưỡng mô tả, không dùng làm điều kiện loại.
""")
    section("5. Data Preprocessing Methodology", f"""
1. **Nạp và nối sheet:** kiểm tra file, đúng hai sheet và đủ tám cột, không bỏ qua sheet lạ.
2. **Loại trùng:** tám trường raw, giữ lần đầu; kiểm tra thêm tám trường chuẩn hóa và ghi log riêng.
   Không có line_item_id nên đây là giả định; hai dòng giống hệt vẫn có thể là giao dịch có chủ đích.
3. **Chuẩn hóa schema:** mapping snake_case công bố; ID sang nullable string, bỏ khoảng trắng hai đầu,
   bỏ hậu tố `.0` của biểu diễn số nguyên, giữ số 0 đầu và hậu tố chữ. Không tạo ID giả.
4. **Ngày và số:** datetime64[ns] giữ thời gian gốc, không đổi timezone; quantity phải nguyên int64;
   giá float64 hữu hạn. Ngày dạng số serial mơ hồ bị từ chối, không tự coi là nanosecond.
   Không làm tròn quantity, không điền giá bằng trung bình, không làm tròn đơn giá.
5. **Phân loại trước lọc mua:** C/c hoặc quantity < 0 là ứng viên returns. Sau kiểm tra trường sự kiện,
   giữ quantity có dấu và mọi price hữu hạn, kể cả 0/âm. Bảo toàn ID khách thiếu ở returns.
6. **Mua hợp lệ:** ID hóa đơn/sản phẩm/ngày hợp lệ, ID khách là chuỗi chữ số, quantity > 0 và price > 0.
   Thiếu tên hoặc country vẫn được giữ null; không suy diễn tên từ tương lai.
7. **Phi hàng hóa:** chỉ loại purchases có mã trong danh sách công khai **và** đã quan sát mô tả xác nhận.
   Returns không áp dụng bộ lọc này để giữ sự kiện hủy/điều chỉnh. Mã chưa phân loại không bị loại tự động.
8. **Amount và xuất:** quantity × unit_price, kiểm tra hữu hạn, sắp xếp ổn định theo thời gian/ID và
   các trường phân biệt dòng; Parquet Snappy không index. Không scale, winsorize hay cap outlier.

Giá trị mua dương trên raw thiếu Customer ID (chưa loại trùng):
**{raw['positive_purchase_amount_missing_customer_gbp']:,.3f} GBP**.
Tại bước lọc ID sau loại trùng và kiểm tra trường sự kiện, giá trị mua dương bị loại:
**{cleaning['positive_purchase_amount_removed_missing_or_invalid_customer_gbp']:,.3f} GBP**.
Đây là hai mẫu số khác nhau. Tổng có dấu trong log bước thiếu ID còn bao gồm các dòng có price âm;
không đồng nhất tổng có dấu đó với tổng mua dương bị mất.

### Số dòng chịu ảnh hưởng ở từng bước

{table(cleaning_log)}

`rows_removed` là số loại thực tế tại bước đó; `rows_routed_to_returns` là số chuyển riêng,
không bị đếm vào rejected. Dòng log load_sheet là thống kê từng sheet, không cộng chúng như số bị loại.
Các bước chuẩn hóa không loại dòng nên rows_removed = 0; số thay đổi định dạng không được diễn giải là số bị loại.

### Dòng và giá trị mua loại theo mã phi hàng hóa

{table(cleaning['excluded_non_merchandise'])}

Giá trị bảng này là purchases sau lọc ID và giá, không phải tổng có dấu raw ở mục 4.
Chính sách phụ thuộc mô tả và danh sách mã; cần nhóm rà soát khi bổ sung nguồn/năm dữ liệu.
""")
    comparison = []
    comparisons = [
        ("Rows", raw["rows"], q["transactions"]["rows"], q["returns"]["rows"]),
        ("Columns", raw["columns"], 9, 9),
        ("Identified customers", raw["cardinality"]["customer_id"], q["transactions"]["cardinality"]["customer_id"], q["returns"]["cardinality"]["customer_id"]),
        ("Distinct invoice IDs", raw["cardinality"]["invoice_id"], q["transactions"]["cardinality"]["invoice_id"], q["returns"]["cardinality"]["invoice_id"]),
        ("Distinct product IDs", raw["cardinality"]["product_id"], q["transactions"]["cardinality"]["product_id"], q["returns"]["cardinality"]["product_id"]),
        ("Countries", raw["cardinality"]["country"], q["transactions"]["cardinality"]["country"], q["returns"]["cardinality"]["country"]),
        ("Missing cells", sum(v["count"] for v in raw["missing"].values()), sum(q["transactions"]["missing"].values()), sum(q["returns"]["missing"].values())),
        ("Exact duplicate excess rows", raw["duplicates"]["total"], q["transactions"]["duplicates"], q["returns"]["duplicates"]),
        ("Start timestamp", raw["date_min"], q["transactions"]["date_min"], q["returns"]["date_min"]),
        ("End timestamp", raw["date_max"], q["transactions"]["date_max"], q["returns"]["date_max"]),
        ("File bytes", q["files"]["raw"]["bytes"], q["files"]["transactions"]["bytes"], q["files"]["returns"]["bytes"]),
    ]
    for metric, before, after, ret in comparisons:
        comparison.append({"Metric": metric, "Raw": before, "Clean transactions": after, "Returns": ret})
    section("6. Before/After Cleaning", f"""
{table(comparison)}

Cardinality raw được tính trên giá trị đã chuẩn hóa để tránh đếm riêng ID số và ID chuỗi.
Missing raw tính trên tám trường, output trên chín trường; total_amount là trường mới.
Dung lượng raw là workbook gồm hai sheet, output là Parquet với lọc dòng và nén khác;
không quy toàn bộ mức giảm dung lượng cho thuật toán nén.

**Đối soát:** {r['raw_rows']:,} = {r['duplicate_rows_removed']:,} duplicates +
{r['rejected_rows']:,} rejected + {r['purchase_rows']:,} purchases + {r['return_rows']:,} returns.
Tỷ lệ giữ purchases = {cleaning['purchase_retention_rate']:.4%};
giữ cả hai tập = {cleaning['combined_retention_rate']:.4%} (mẫu số: toàn bộ dòng raw).
Tổng hai file chính: {q['files']['processed_total_bytes']:,} byte,
bằng {q['files']['processed_to_raw_ratio']:.2%} raw; không gồm samples/notebook/figures.
""")
    descriptions = {
        "invoice_id": ("string", "Mã", "Hóa đơn nguyên bản sau chuẩn hóa", "Không", "Không", "Chữ cái đầu tùy chọn rồi chữ số; C/c được giữ ở returns"),
        "product_id": ("string", "Mã", "Mã mặt hàng; giữ hậu tố chữ", "Không", "Không", "Không rỗng/control/fractional numeric/infinity; mã lạ được rà soát"),
        "product_name": ("string", "Văn bản", "Mô tả tại thời điểm ghi nhận", "Có", "Có", "Trim; không điền tên từ tương lai"),
        "quantity": ("int64", "Đơn vị", "Số lượng có dấu", "Không", "Không", "Purchases >0; returns giữ dấu, C có thể dương/0"),
        "invoice_date": ("datetime64[ns]", "Thời gian", "Thời điểm sự kiện", "Không", "Không", "Datetime hợp lệ, naive, không chỉ ngày"),
        "unit_price": ("float64", "GBP/đơn vị", "Đơn giá gốc", "Không", "Không", "Hữu hạn; purchases >0, returns cho phép 0/âm"),
        "customer_id": ("string", "Mã", "Định danh khách", "Không", "Có", "Purchases: chuỗi chữ số; returns: ID chuẩn hóa gốc/null"),
        "country": ("string", "Văn bản", "Quốc gia ghi trên giao dịch", "Có", "Có", "Trim; không suy ra quốc tịch"),
        "total_amount": ("float64", "GBP", "quantity × unit_price", "Không", "Không", "Hữu hạn; signed ở returns; purchases >0; rtol=1e-12, atol=1e-8"),
    }
    contract = []
    for column in OUTPUT_COLUMNS:
        dtype, unit, meaning, null_tx, null_ret, constraint = descriptions[column]
        tx_value = transactions[column].dropna().iloc[0] if transactions[column].notna().any() else None
        ret_value = returns[column].dropna().iloc[0] if returns[column].notna().any() else None
        contract.append({"Column": column, "Dtype": dtype, "Đơn vị": unit, "Ý nghĩa": meaning,
                         "Nullable purchase": null_tx, "Nullable return": null_ret,
                         "Ví dụ purchase thực tế": str(tx_value), "Ví dụ return thực tế": str(ret_value),
                         "Ràng buộc": constraint})
    section("7. Data Contract", f"""
Hai file dùng đúng chín cột và thứ tự dưới đây, không có index/feature/label/prediction.
**Returns dùng cùng schema là quy ước triển khai của TV1**, vì cẩm nang chưa quy định chi tiết.
Các ví dụ được đọc trực tiếp từ mỗi output; không phải giá trị mẫu giả định.

{table(contract)}

Arrow string có thể biểu diễn bằng `large_string`; khi đọc pandas vẫn là nullable `string`.
Quantity là `int64`, timestamp Arrow là `timestamp[ns]`, các trường tiền là `double`.
Không chuyển thời gian sang timezone Việt Nam. Tiền dùng GBP, giữ chính xác giá đầu vào float,
chỉ làm tròn **hiển thị**; không dùng trị tuyệt đối với returns.
Giá không dương ở returns được giữ để kiểm tra, không khẳng định là giá hoàn tiền hợp lệ về nghiệp vụ.
""")
    eda_parts = ["Các tính toán được thực thi trong `notebooks/01_eda.ipynb`; số liệu tổng hợp trong `eda_tables.json`.\n"]
    for filename, note in tables["figure_notes"].items():
        eda_parts.extend([f"### {filename.removesuffix('.png').replace('_', ' ')}", "",
                          f"![{filename}](figures/{filename})", "", note, ""])
    eda_parts.extend(["### Bảng giá trị mua và hoạt động theo tháng", "", table(tables["monthly"]), "",
                      "### Top quốc gia", "", table(tables["countries"][:10]), "",
                      "### Tần suất mua", "", table([tables["purchase_frequency"]]), "",
                      "### Purchase gap", "", table([tables["purchase_gaps"]]), "",
                      "Khoảng cách tính giữa ngày mua khác nhau; tỷ lệ tính trên khoảng cách hoàn tất, không trên toàn bộ khách.", "",
                      "### Mua lại cùng sản phẩm", "", table([tables["product_repurchase"]]), "",
                      "Tỷ lệ từng sản phẩm = khách mua mã đó ở >=2 hóa đơn / toàn bộ khách mua mã đó; bảng so sánh dùng >=20 khách.", "",
                      "### Returns và ngoại lệ", "", table([{'Metric': k, 'Value': v} for k, v in tables['returns'].items() if k != 'monthly']), "",
                      table(pd.DataFrame(tables["outliers"]).T, index=True), "",
                      "### Consistency cấp hóa đơn sau làm sạch", "", table([tables["invoice_consistency"]]), "",
                      "Nếu invoice_id thuộc nhiều khách, thống kê đơn dùng (customer_id, invoice_id). ",
                      "Nếu có nhiều timestamp trên cùng khóa đơn, thời điểm đại diện là min trong EDA; tháng giá trị mua vẫn dựa trên từng dòng.",
                      "Không sửa dữ liệu bàn giao để che xung đột. AOV dùng distinct invoice_id khi không xung đột khách; nếu có thì công bố khóa ghép.", "",
                      f"AOV hiện tại: {tables['revenue']['average_order_value_gbp']:,.2f} GBP, mẫu số {tables['revenue']['aov_denominator']:,} {tables['revenue']['aov_definition']}."])
    section("8. Exploratory Data Analysis", "\n".join(eda_parts))
    findings = []
    for finding in tables["findings"]:
        findings.extend([f"### {finding['title']}", "",
                         f"**Observation / Evidence:** {finding['evidence']}", "",
                         f"**Interpretation:** {finding['interpretation']}", "",
                         f"**Implication:** {finding['implication']}", "",
                         f"**Limitation:** {finding['limitation']}", ""])
    section("9. Key Findings", "\n".join(findings))
    section("10. Limitations", """
- Không có nhãn churn, thông tin chuyển sang đối thủ, độ hài lòng hay nguyên nhân ngừng mua.
- Không có lịch sử tồn kho đầy đủ, không phân biệt chắc chắn hết hàng và không còn nhu cầu.
- Missing Customer ID làm thiếu lịch sử cá nhân; không thể khẳng định tập sạch đại diện toàn bộ doanh nghiệp.
- Không thể khẳng định churn vĩnh viễn từ việc không mua trong một kỳ.
- Không có line_item_id; loại trùng hoàn toàn là giả định có thể làm mất dòng trùng hợp lệ.
- Không ghép được mọi returns với hóa đơn gốc; tổng có dấu không xác nhận tiền đã hoàn.
- Chu kỳ mua chỉ đo ở khoảng hoàn tất; khách một ngày mua không có gap, không được điền 0.
- Thời gian quan sát của khách khác nhau; có kiểm duyệt biên trái/phải; tháng cuối không đầy đủ.
- Chỉ khoảng hai năm lịch sử, chưa chứng minh mùa vụ bền vững hay quan hệ nhân quả.
- Không phân loại chắc chắn mọi mã lạ; xem danh sách còn giữ trong data_quality.json và rà soát trước khai phá giỏ hàng.
- Định dạng số dùng float64; có sai số số học, kiểm tra theo tolerance, không làm tròn giá đầu vào.
""")
    tests = test_summary(root)
    repro_path, validation_path = root / "reports/reproducibility.json", root / "reports/delivery_validation.json"
    repro = json.loads(repro_path.read_text(encoding="utf-8")) if repro_path.is_file() else {"passed": False, "status": "NOT RUN"}
    validation = json.loads(validation_path.read_text(encoding="utf-8")) if validation_path.is_file() else {"status": "Final saved-notebook validation pending"}
    section("11. Testing and Validation", f"""
JUnit thực tế: `{json.dumps(tests, ensure_ascii=False)}`; xem `test_results.xml`.
Kiểm thử bao phủ schema, ID/null, trùng, C/c, quantity âm/0/phân số/overflow,
giá 0/âm/NaN/infinity, ngày sai, ID thiếu ở hai nhánh, outlier, mã đặc biệt,
đối soát, nguồn không chồng lấn, Parquet round-trip, samples và pipeline workbook nhỏ.
Fixture giả chỉ tồn tại trong unit tests với tmp_path; artifacts thực tế lấy từ workbook.

Pipeline toàn bộ dữ liệu: schema={q['validation']['schema']},
đối soát={q['validation']['row_reconciliation']}, round-trip={q['validation']['parquet_round_trip']},
raw không đổi={q['validation']['raw_unchanged']}.

Reproducibility thực tế: `{json.dumps(repro, ensure_ascii=False)}`.
Chạy lại toàn pipeline, so sánh DataFrame chính xác, schema, toàn bộ quality report và checksum raw;
không yêu cầu Parquet giống từng byte giữa các phiên bản thư viện.

Kiểm chứng cuối notebook/artifacts: `{json.dumps(validation, ensure_ascii=False)}`.
Kết quả của các cell phân tích và hình được lưu trong notebook đã thực thi.
Không ghi PASS cho kiểm tra chưa chạy; bản báo cáo cuối được cập nhật sau khi kiểm tra notebook đã lưu.

SHA-256 raw trước/sau: `{q['validation']['raw_sha256_before']}`.
""")
    versions = environment_versions()
    section("12. Reproduction Guide", f"""
Python thực tế: **{versions['python']}**, Windows PowerShell. Các đường dẫn trong code dùng pathlib,
mặc định lấy project root theo vị trí module. Không hardcode ổ đĩa. Không thay Python hệ thống.
Môi trường `.venv` là cục bộ; không chuyển nguyên venv sang máy khác, hãy tạo lại.

{table([{'Dependency': k, 'Version': v} for k, v in versions.items()])}

Đặt workbook ở `data/raw/online_retail_II.xlsx`. Từ project root:

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r reports/dependencies-tv1.txt
.\\.venv\\Scripts\\python.exe -m pytest tests/test_preprocessing.py -q --junitxml=reports/test_results.xml
.\\.venv\\Scripts\\python.exe -m src.data.preprocessing
.\\.venv\\Scripts\\python.exe -m src.data.preprocessing --input data/raw/online_retail_II.xlsx --output-dir data/processed --report-dir reports
.\\.venv\\Scripts\\python.exe -m src.data.verify_reproducibility
.\\.venv\\Scripts\\python.exe -m src.data.build_eda_notebook
.\\.venv\\Scripts\\python.exe -m src.data.execute_eda
.\\.venv\\Scripts\\python.exe -m src.data.verify_delivery
```

Hai lệnh preprocessing phía trên minh họa mặc định và CLI; chỉ cần một lệnh cho mỗi lần chạy.
`execute_eda` dùng kernelspec cục bộ trong `.venv/share/jupyter/kernels/tv1-local`, trỏ đúng Python đang chạy,
không đăng ký kernel vào tài khoản toàn hệ thống. Script xác định đường dẫn runtime cục bộ.
Notebook có thể mở bằng `.\\.venv\\Scripts\\python.exe -m jupyter lab notebooks/01_eda.ipynb`;
chọn kernel TV1 và Restart Kernel / Run All. Khi tạo notebook mới bằng builder, output cũ bị thay thế;
cần chạy `execute_eda` ngay sau đó.

Đọc dữ liệu:

```python
from pathlib import Path
import pandas as pd
from src.data.preprocessing import validate_processed_data
transactions = pd.read_parquet(Path('data/processed/transactions.parquet'))
returns = pd.read_parquet(Path('data/processed/returns.parquet'))
validate_processed_data(transactions)
validate_processed_data(returns, returns=True)
```

Đối chiếu `data_quality.json`, `cleaning_log.csv`, `reproducibility.json`, `delivery_validation.json`,
và `test_results.xml`. File `dependencies-tv1.txt` chỉ thuộc module TV1, không sửa requirements.txt của TV5.
Để chạy trên nguồn khác, dùng CLI và xem lại schema/sheet/chính sách mã; không bảo đảm mọi workbook bán lẻ dùng cùng quy ước.
""")
    section("13. Data Handover", f"""
### File chính

{table([{'File': f'data/processed/{name}.parquet', 'Rows': q[name]['rows'], 'Bytes': q['files'][name]['bytes'], 'Start': q[name]['date_min'], 'End': q[name]['date_max']} for name in ['transactions', 'returns']])}

Cả hai ở cấp dòng mặt hàng, cùng schema chín cột mục 7, GBP và thời gian naive.
`src/data/preprocessing.py` là logic làm sạch chính; notebook chỉ phân tích dữ liệu đã xác thực.
`reports/eda.md`, `data_quality.json`, `cleaning_log.csv`, `eda_tables.json` và 12 PNG là tài liệu đối chiếu.

### Mẫu tích hợp

Chọn {q['samples']['customer_count']} khách từ danh sách ID đã sắp xếp của hợp hai tập, RNG seed 42,
không hoàn lại; giữ **toàn bộ lịch sử sạch** của cùng tập ID trong transactions và returns.
Mẫu không chứa returns thiếu ID vì không thể gắn vào khách được chọn; không đại diện thống kê cho toàn tập.
ID được chọn ghi trong `data_quality.json: samples.customer_ids`.

{table([{'File': f'data/processed/samples/{name}_sample.parquet', 'Rows': value['rows'], 'Bytes': value['bytes']} for name, value in q['samples']['files'].items()])}

### TV2

Nhận hai Parquet, sample, schema và quality report. Frequency đếm invoice_id khác nhau theo khách;
không đếm dòng mặt hàng. Khi làm cancel_count phải định nghĩa hóa đơn hủy, đếm invoice duy nhất và
loại customer_id thiếu; không coi mỗi dòng returns là một lần hủy. Gap có thể trên 30 ngày.
Không dùng các thống kê EDA toàn kỳ làm feature cho thời điểm quá khứ. Không tạo ID giả.
TV1 không tạo feature, snapshot, nhãn hoặc train/validation/test.

### TV3

Nhận transactions, mẫu, các mã phi hàng hóa đã loại và danh sách mã chưa phân loại.
Quan hệ invoice_id–product_id vẫn ở cấp mặt hàng; mã có hậu tố chữ được giữ.
Đọc consistency cấp invoice trước khi ghép giỏ hàng; tên sản phẩm chỉ là mô tả.
Không coi mã lạ là phí chỉ vì có chữ. TV1 không chạy clustering hoặc association rules.

### TV5

Nhận transactions, EDA đã chạy, báo cáo tiếng Việt, PNG, quality JSON, samples,
hướng dẫn đọc và `dependencies-tv1.txt`. Trình bày rõ giá trị mua sạch khác doanh thu ròng toàn cửa hàng.
TV1 không tạo dashboard, API, README chung, slide nhóm, commit hoặc push.
Workspace ban đầu không phải Git repository; không khởi tạo repository hay đổi branch.
Nếu nhóm đã tạo repo, người dùng có thể chọn nhánh `feat/preprocessing` rồi stage riêng file TV1 sau khi rà soát;
chính sách lưu raw/Parquet/venv do nhóm quyết định, không upload tự động.
""")
    section("14. References", """
1. Chen, D. (2012). **Online Retail II** [Dataset]. UCI Machine Learning Repository.
   https://archive.ics.uci.edu/dataset/502/online+retail+ii ; https://doi.org/10.24432/C5CG6D .
   Đã đọc trang mô tả nguồn và đối chiếu workbook tại workspace. Giấy phép CC BY 4.0 theo UCI.
2. **Cẩm nang đồ án Data Mining · 7 ngày**. https://sang2439.github.io/DataminingWeb/ .
   Đã truy cập và đọc các phần phạm vi, kiến trúc, TV1, lịch trình, contract, Git và nghiệm thu;
   bản HTML đã đọc được lưu tại `references/project_guide.html` để đối chiếu ngoại tuyến.
   Web reader ban đầu không truy cập được; tải trang bằng HTTP từ môi trường thực thi đã thành công.
3. **MASTER PROMPT — TV1: DATA ENGINEER** do người dùng cung cấp trong phiên làm việc:
   yêu cầu chi tiết preprocessing, returns nullable, EDA, kiểm thử và giới hạn phạm vi.

Không dùng số liệu của bài viết tham khảo làm kết quả thực nghiệm. Không có thuật toán ML hoặc
module TV2–TV5 được triển khai trong phần bàn giao này.
""")
    path = root / "reports/eda.md"
    path.write_text("\n\n".join(output), encoding="utf-8")
    return path
