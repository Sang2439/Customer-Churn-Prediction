# Báo cáo tiền xử lý dữ liệu và phân tích khám phá — TV1



**Đề tài:** Customer Churn Prediction & Customer Behavior Mining.  

**Phạm vi:** DE-01–DE-05; mọi thống kê thực nghiệm tính từ workbook và artifacts trong workspace.



## 1. Giới thiệu

Bài toán chung là khảo sát hành vi mua và khả năng khách không quay lại trong một kỳ quan sát.
Module TV1 chịu trách nhiệm dữ liệu đầu vào, làm sạch, xác thực, EDA và bàn giao.
Chất lượng định danh, hóa đơn và thời gian quyết định tính đúng của lịch sử khách hàng và
giỏ hàng. Báo cáo này không triển khai feature engineering, nhãn churn hay thuật toán khai phá/học máy.



## 2. Mô tả Dataset

Nguồn gốc: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii),
Chen (2012), DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D).
UCI mô tả dữ liệu của doanh nghiệp bán lẻ trực tuyến tại Anh, có nhiều khách mua buôn.
Không tải lại dữ liệu; đầu vào thực tế là `data/raw/online_retail_II.xlsx`.

Đơn vị quan sát là **một dòng mặt hàng trên hóa đơn**, không phải một đơn hàng hay một khách hàng.
Workbook thực tế có **1,067,371 dòng, 8 cột, 2 sheet**;
thời gian **2009-12-01T07:45:00 đến 2011-12-09T12:50:00** (không có timezone).

| Sheet | Rows | Columns | Exact duplicates within sheet |
| --- | --- | --- | --- |
| Year 2009-2010 | 525,461 | 8 | 6,865 |
| Year 2010-2011 | 541,910 | 8 | 5,268 |

| Raw column | Ý nghĩa | Contract |
| --- | --- | --- |
| Invoice | Mã hóa đơn | invoice_id |
| StockCode | Mã mặt hàng | product_id |
| Description | Tên mặt hàng | product_name |
| Quantity | Số đơn vị có dấu | quantity |
| InvoiceDate | Thời điểm ghi nhận | invoice_date |
| Price | Đơn giá GBP | unit_price |
| Customer ID | Mã khách hàng | customer_id |
| Country | Trường quốc gia của giao dịch | country |

File raw: 45,622,278 byte = 45.622278 MB = 43.508795 MiB.
RAM DataFrame raw: 250,510,862 byte. Kiểu dữ liệu raw: `{"Invoice": "object", "StockCode": "object", "Description": "object", "Quantity": "int64", "InvoiceDate": "datetime64[us]", "Price": "float64", "Customer ID": "object", "Country": "str"}`.
MB dùng 10^6 byte; MiB dùng 2^20 byte.



## 3. Data Understanding

Một khách có thể có nhiều hóa đơn; mỗi hóa đơn chứa nhiều dòng sản phẩm và có thể lặp mã sản phẩm.
Một sản phẩm có thể mang nhiều mô tả theo thời gian. Vì vậy không xóa trùng theo invoice_id hay
invoice_id + product_id. Tiền tố C/c biểu thị hủy theo quy ước UCI; quantity âm còn có thể là
điều chỉnh tồn kho. Không coi mọi số âm là một lần trả hàng thực tế, không dùng sự kiện hủy như lượt mua mới.
Không có nhãn churn trực tiếp, nguyên nhân rời bỏ hay khóa nối mọi hoàn trả về đơn gốc.



## 4. Data Quality Assessment

### Missing values

| Raw column | count | Missing (%) | native_nulls | empty_or_whitespace | nonstandard_tokens |
| --- | --- | --- | --- | --- | --- |
| Invoice | 0 | 0 | 0 | 0 | {} |
| StockCode | 0 | 0 | 0 | 0 | {} |
| Description | 4,382 | 0.410541 | 0 | 4,382 | {} |
| Quantity | 0 | 0 | 0 | 0 | {} |
| InvoiceDate | 0 | 0 | 0 | 0 | {} |
| Price | 0 | 0 | 0 | 0 | {} |
| Customer ID | 243,007 | 22.766873 | 0 | 243,007 | {} |
| Country | 0 | 0 | 0 | 0 | {} |

Null gốc, chuỗi trắng và các token thiếu như nan/None/null được thống kê riêng.
Đọc Excel với `keep_default_na=False` để tránh làm mất dấu vết chuỗi biểu diễn missing.

### Duplicate records

| Metric | Value |
| --- | --- |
| total | 34,335 |
| rate | 0.032168 |
| within_sheets | 12,133 |
| cross_sheet_excess | 22,202 |

`total` là số dòng thừa theo `duplicated(keep='first')` trên tám trường gốc.
`cross_sheet_excess = total - tổng duplicates nội bộ`; đây là phần trùng phát sinh khi kết hợp sheet,
không phải số cặp giao dịch trùng. Sau chuẩn hóa có thêm 0 dòng trùng.

### Giá trị bất thường (độc lập, có thể chồng lấn)

| Issue | Raw rows |
| --- | --- |
| quantity_negative | 22,950 |
| quantity_zero | 0 |
| quantity_missing_or_non_numeric | 0 |
| quantity_non_numeric | 0 |
| quantity_non_integer | 0 |
| quantity_infinite | 0 |
| price_negative | 5 |
| price_zero | 6,202 |
| price_missing_or_non_numeric | 0 |
| price_non_numeric | 0 |
| price_infinite | 0 |
| invoice_C | 19,494 |
| invalid_invoice | 0 |
| invalid_product | 0 |
| invalid_or_missing_customer | 243,007 |
| invalid_date | 0 |
| unusual_invoice_format | 6 |

| index | count | mean | std | min | 25% | 50% | 75% | 90% | 95% | 99% | max | iqr_lower | iqr_upper | outside_1_5_iqr | top_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| quantity | 1,067,371 | 9.938898 | 172.705794 | -80,995 | 1 | 3 | 10 | 24 | 30 | 100 | 80,995 | -12.5 | 23.5 | 116,489 | [80995.0, 74215.0, 19152.0, 12960.0, 12960.0] |
| unit_price | 1,067,371 | 4.649388 | 123.553059 | -53,594.36 | 1.25 | 2.1 | 4.15 | 7.95 | 9.95 | 18 | 38,970 | -3.1 | 8.5 | 68,105 | [38970.0, 25111.09, 25111.09, 18910.69, 17836.46] |

### Consistency

| Kiểm tra | Nhóm có nhiều giá trị |
| --- | --- |
| product_multiple_names | 1,214 |
| invoice_multiple_customers | 0 |
| invoice_multiple_times | 83 |
| customer_multiple_countries | 13 |

Các ví dụ xung đột thực tế được lưu trong `data_quality.json: raw.consistency.*.examples`.
Nhiều mô tả sản phẩm có thể do đổi tên; khách có thể giao dịch từ nhiều quốc gia.
Không tự gộp mã khách, sửa tên hay xóa toàn bộ các nhóm này.

### Mã mặt hàng đặc biệt

Có 134,986 dòng có mã chứa chữ,
202 dòng có ký tự đặc biệt.
Bảng dưới khảo sát mã ngoài dạng 5 chữ số + hậu tố chữ và mã thuộc danh sách kiểm tra công khai.

| product_id | names | rows | signed_amount_gbp | confirmed_non_merchandise |
| --- | --- | --- | --- | --- |
| ADJUST | ["Adjustment by Peter on 24/05/2010 1", "Adjustment by john on 26/01/2010 16", "Adjustment by john on 26/01/2010 17"] | 67 | 6,835.24 | 1 |
| ADJUST2 | ["Adjustment by Peter on Jun 25 2010"] | 3 | 731.05 | 1 |
| AMAZONFEE | ["AMAZON FEE"] | 43 | -260,763.58 | 1 |
| B | ["Adjust bad debt"] | 6 | -147,614.08 | 1 |
| BANK CHARGES | ["Bank Charges"] | 102 | -35,562.629 | 1 |
| C2 | ["CARRIAGE"] | 282 | 13,386 | 1 |
| C3 | [] | 1 | 0 | 0 |
| CRUK | ["CRUK Commission"] | 16 | -7,933.43 | 1 |
| D | ["Discount"] | 177 | -13,484.54 | 1 |
| DCGS0003 | ["BOXED GLASS ASHTRAY", "ebay"] | 14 | 32.59 | 0 |
| DCGS0004 | ["HAYNES CAMPER SHOULDER BAG"] | 5 | 67.94 | 0 |
| DCGS0006 | [] | 1 | 0 | 0 |
| DCGS0016 | [] | 1 | 0 | 0 |
| DCGS0027 | [] | 1 | 0 | 0 |
| DCGS0036 | [] | 1 | 0 | 0 |
| DCGS0037 | ["KEY-RING CORKSCREW"] | 2 | 12.72 | 0 |
| DCGS0039 | [] | 1 | 0 | 0 |
| DCGS0041 | ["HAYNES MINI-COOPER PLAYING CARDS"] | 1 | 5.06 | 0 |
| DCGS0044 | ["HANDZ-OFF CAR FRESHENER"] | 1 | 2.57 | 0 |
| DCGS0053 | [] | 1 | 0 | 0 |
| DCGS0055 | [] | 1 | 0 | 0 |
| DCGS0056 | [] | 1 | 0 | 0 |
| DCGS0057 | [] | 1 | 0 | 0 |
| DCGS0058 | ["MISO PRETTY  GUM"] | 31 | 34.82 | 0 |
| DCGS0059 | [] | 1 | 0 | 0 |
| DCGS0060 | [] | 1 | 0 | 0 |
| DCGS0062 | ["ROAD-RAGE CAR FRESHENER"] | 2 | 2.51 | 0 |
| DCGS0066N | ["NAVY CUDDLES DOG HOODIE"] | 4 | 17.3 | 0 |
| DCGS0066P | [] | 1 | 0 | 0 |
| DCGS0067 | ["ebay"] | 1 | 0 | 0 |
| DCGS0068 | ["DOGS NIGHT COLLAR", "ebay"] | 3 | 17.12 | 0 |
| DCGS0069 | ["OOH LA LA DOGS COLLAR", "ebay"] | 6 | 80.31 | 0 |
| DCGS0070 | ["CAMOUFLAGE DOG COLLAR"] | 3 | 25.44 | 0 |
| DCGS0071 | [] | 1 | 0 | 0 |
| DCGS0072 | ["CAT CAMOUFLAGUE COLLAR"] | 4 | 20.68 | 0 |
| DCGS0073 | ["ebay"] | 1 | 0 | 0 |
| DCGS0074 | [] | 1 | 0 | 0 |
| DCGS0075 | ["CAMOUFLAGUE DOG LEAD"] | 1 | 12.72 | 0 |
| DCGS0076 | ["SUNJAR LED NIGHT NIGHT LIGHT"] | 15 | 292.09 | 0 |
| DCGSLBOY | [] | 1 | 0 | 0 |
| DCGSLGIRL | [] | 1 | 0 | 0 |
| DCGSSBOY | ["BOYS PARTY BAG", "update"] | 23 | 251.35 | 0 |
| DCGSSGIRL | ["GIRLS PARTY BAG", "update"] | 25 | 295.63 | 0 |
| DOT | ["DOTCOM POSTAGE"] | 1,446 | 322,647.47 | 1 |
| GIFT | [] | 1 | 0 | 0 |
| M | ["Manual"] | 1,421 | -82,796.32 | 1 |
| PADS | ["PADS TO MATCH ALL CUSHIONS"] | 19 | -36.583 | 0 |
| POST | ["POSTAGE"] | 2,122 | 112,341 | 1 |
| S | ["SAMPLES"] | 104 | -6,065.8 | 1 |
| SP1002 | ["KID'S CHALKBOARD/EASEL"] | 3 | 14.75 | 0 |
| TEST001 | ["This is a test product."] | 15 | 202.5 | 1 |
| TEST002 | ["This is a test product."] | 2 | 1 | 1 |
| gift_0001_10 | ["Dotcomgiftshop Gift Voucher £10.00"] | 16 | 126.21 | 1 |
| gift_0001_20 | ["Dotcomgiftshop Gift Voucher £20.00", "to push order througha s stock was"] | 29 | 471.06 | 1 |
| gift_0001_30 | ["Dotcomgiftshop Gift Voucher £30.00"] | 29 | 610.09 | 1 |
| gift_0001_40 | ["Dotcomgiftshop Gift Voucher £40.00"] | 7 | 166.09 | 1 |
| gift_0001_50 | ["Dotcomgiftshop Gift Voucher £50.00"] | 8 | 253.59 | 1 |
| gift_0001_60 | [] | 2 | 0 | 0 |
| gift_0001_70 | ["Dotcomgiftshop Gift Voucher £70.00"] | 3 | 59.57 | 1 |
| gift_0001_80 | ["Dotcomgiftshop Gift Voucher £80.00"] | 4 | 0 | 1 |
| gift_0001_90 | [] | 2 | 0 | 0 |
| m | ["Manual"] | 5 | 15.05 | 1 |

Tên thực tế là bằng chứng phân loại, không suy luận từ việc mã có chữ.
`PADS` có mô tả mặt hàng nên được giữ. Các voucher có mô tả xác nhận, phí, chiết khấu,
manual và adjustment nằm trong chính sách phi hàng hóa; mã chưa đủ bằng chứng vẫn giữ và cần nhóm xem xét.
Outlier chi tiết xem mục 8; IQR chỉ là ngưỡng mô tả, không dùng làm điều kiện loại.



## 5. Data Preprocessing Methodology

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
**3,229,165.390 GBP**.
Tại bước lọc ID sau loại trùng và kiểm tra trường sự kiện, giá trị mua dương bị loại:
**3,101,456.180 GBP**.
Đây là hai mẫu số khác nhau. Tổng có dấu trong log bước thiếu ID còn bao gồm các dòng có price âm;
không đồng nhất tổng có dấu đó với tổng mua dương bị mất.

### Số dòng chịu ảnh hưởng ở từng bước

| step | description | rows_before | rows_after | rows_removed | rows_routed_to_returns | reason |
| --- | --- | --- | --- | --- | --- | --- |
| load_sheet | load sheet | 525,461 | 525,461 | 0 | 0 | Year 2009-2010 |
| load_sheet | load sheet | 541,910 | 541,910 | 0 | 0 | Year 2010-2011 |
| combine_sheets | combine sheets | 1,067,371 | 1,067,371 | 0 | 0 | All expected sheets combined in workbook order |
| exact_duplicate_removal | exact duplicate removal | 1,067,371 | 1,033,036 | 34,335 | 0 | All eight original fields; keep first |
| normalize_columns | normalize columns | 1,033,036 | 1,033,036 | 0 | 0 | Exact eight-field contract mapping |
| normalize_data_types | normalize data types | 1,033,036 | 1,033,036 | 0 | 0 | Nullable strings; finite numerics checked later; naive ns dates |
| normalized_duplicate_removal | normalized duplicate removal | 1,033,036 | 1,033,036 | 0 | 0 | All eight normalized fields; separately audited |
| classify_return_candidates | classify return candidates | 1,033,036 | 1,033,036 | 0 | 0 | Before positive-purchase filters: 22497 C-prefix OR negative-quantity candidates |
| invalid_identifiers | invalid identifiers | 1,033,036 | 1,033,036 | 0 | 0 | Missing/malformed invoice or product ID |
| invalid_dates | invalid dates | 1,033,036 | 1,033,036 | 0 | 0 | Unparseable or missing invoice_date |
| invalid_numeric_values | invalid numeric values | 1,033,036 | 1,033,036 | 0 | 0 | Finite price; finite integral int64 quantity, no rounding |
| invalid_total_amount | invalid total amount | 1,033,036 | 1,033,036 | 0 | 0 | Product of quantity and price must be finite |
| route_returns | route returns | 1,033,036 | 1,010,539 | 0 | 22,497 | Preserve signed quantity, any finite price, nullable customer, and non-merchandise events |
| missing_or_invalid_purchase_customer | missing or invalid purchase customer | 1,010,539 | 779,495 | 231,044 | 0 | No inferred/fabricated customer identifiers |
| non_positive_purchase_quantity | non positive purchase quantity | 779,495 | 779,495 | 0 | 0 | Purchases require quantity > 0 |
| non_positive_purchase_price | non positive purchase price | 779,495 | 779,425 | 70 | 0 | Purchases require unit_price > 0 |
| confirmed_non_merchandise | confirmed non merchandise | 779,425 | 776,596 | 2,829 | 0 | Explicit code list AND description evidence; unknown codes retained |
| compute_total_amount | compute total amount | 776,596 | 776,596 | 0 | 0 | quantity * unit_price in GBP; also computed on returns |
| final_validation | final validation | 776,596 | 776,596 | 0 | 0 | Contract, row reconciliation, source-row disjointness checked |
| export_parquet | export parquet | 776,596 | 776,596 | 0 | 0 | Both outputs and samples read back; exact frame equality |

`rows_removed` là số loại thực tế tại bước đó; `rows_routed_to_returns` là số chuyển riêng,
không bị đếm vào rejected. Dòng log load_sheet là thống kê từng sheet, không cộng chúng như số bị loại.
Các bước chuẩn hóa không loại dòng nên rows_removed = 0; số thay đổi định dạng không được diễn giải là số bị loại.

### Dòng và giá trị mua loại theo mã phi hàng hóa

| product_id | rows | amount_gbp |
| --- | --- | --- |
| ADJUST | 32 | 3,538.52 |
| ADJUST2 | 3 | 731.05 |
| BANK CHARGES | 31 | 450.001 |
| C2 | 248 | 12,546 |
| D | 5 | 397.89 |
| DOT | 16 | 11,906.36 |
| M | 681 | 151,777.67 |
| POST | 1,803 | 124,648.04 |
| TEST001 | 9 | 225 |
| TEST002 | 1 | 1 |

Giá trị bảng này là purchases sau lọc ID và giá, không phải tổng có dấu raw ở mục 4.
Chính sách phụ thuộc mô tả và danh sách mã; cần nhóm rà soát khi bổ sung nguồn/năm dữ liệu.



## 6. Before/After Cleaning

| Metric | Raw | Clean transactions | Returns |
| --- | --- | --- | --- |
| Rows | 1,067,371 | 776,596 | 22,497 |
| Columns | 8 | 9 | 9 |
| Identified customers | 5,942 | 5,852 | 2,572 |
| Distinct invoice IDs | 53,628 | 36,594 | 11,685 |
| Distinct product IDs | 5,304 | 4,621 | 4,089 |
| Countries | 43 | 41 | 36 |
| Missing cells | 247,389 | 0 | 6,740 |
| Exact duplicate excess rows | 34,335 | 0 | 0 |
| Start timestamp | 2009-12-01T07:45:00 | 2009-12-01T07:45:00 | 2009-12-01T10:33:00 |
| End timestamp | 2011-12-09T12:50:00 | 2011-12-09T12:50:00 | 2011-12-09T11:58:00 |
| File bytes | 45,622,278 | 6,245,240 | 480,955 |

Cardinality raw được tính trên giá trị đã chuẩn hóa để tránh đếm riêng ID số và ID chuỗi.
Missing raw tính trên tám trường, output trên chín trường; total_amount là trường mới.
Dung lượng raw là workbook gồm hai sheet, output là Parquet với lọc dòng và nén khác;
không quy toàn bộ mức giảm dung lượng cho thuật toán nén.

**Đối soát:** 1,067,371 = 34,335 duplicates +
233,943 rejected + 776,596 purchases + 22,497 returns.
Tỷ lệ giữ purchases = 72.7578%;
giữ cả hai tập = 74.8655% (mẫu số: toàn bộ dòng raw).
Tổng hai file chính: 6,726,195 byte,
bằng 14.74% raw; không gồm samples/notebook/figures.



## 7. Data Contract

Hai file dùng đúng chín cột và thứ tự dưới đây, không có index/feature/label/prediction.
**Returns dùng cùng schema là quy ước triển khai của TV1**, vì cẩm nang chưa quy định chi tiết.
Các ví dụ được đọc trực tiếp từ mỗi output; không phải giá trị mẫu giả định.

| Column | Dtype | Đơn vị | Ý nghĩa | Nullable purchase | Nullable return | Ví dụ purchase thực tế | Ví dụ return thực tế | Ràng buộc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| invoice_id | string | Mã | Hóa đơn nguyên bản sau chuẩn hóa | Không | Không | 489434 | C489449 | Chữ cái đầu tùy chọn rồi chữ số; C/c được giữ ở returns |
| product_id | string | Mã | Mã mặt hàng; giữ hậu tố chữ | Không | Không | 21232 | 21871 | Không rỗng/control/fractional numeric/infinity; mã lạ được rà soát |
| product_name | string | Văn bản | Mô tả tại thời điểm ghi nhận | Có | Có | STRAWBERRY CERAMIC TRINKET BOX | SAVE THE PLANET MUG | Trim; không điền tên từ tương lai |
| quantity | int64 | Đơn vị | Số lượng có dấu | Không | Không | 24 | -12 | Purchases >0; returns giữ dấu, C có thể dương/0 |
| invoice_date | datetime64[ns] | Thời gian | Thời điểm sự kiện | Không | Không | 2009-12-01 07:45:00 | 2009-12-01 10:33:00 | Datetime hợp lệ, naive, không chỉ ngày |
| unit_price | float64 | GBP/đơn vị | Đơn giá gốc | Không | Không | 1.25 | 1.25 | Hữu hạn; purchases >0, returns cho phép 0/âm |
| customer_id | string | Mã | Định danh khách | Không | Có | 13085 | 16321 | Purchases: chuỗi chữ số; returns: ID chuẩn hóa gốc/null |
| country | string | Văn bản | Quốc gia ghi trên giao dịch | Có | Có | United Kingdom | Australia | Trim; không suy ra quốc tịch |
| total_amount | float64 | GBP | quantity × unit_price | Không | Không | 30.0 | -15.0 | Hữu hạn; signed ở returns; purchases >0; rtol=1e-12, atol=1e-8 |

Arrow string có thể biểu diễn bằng `large_string`; khi đọc pandas vẫn là nullable `string`.
Quantity là `int64`, timestamp Arrow là `timestamp[ns]`, các trường tiền là `double`.
Không chuyển thời gian sang timezone Việt Nam. Tiền dùng GBP, giữ chính xác giá đầu vào float,
chỉ làm tròn **hiển thị**; không dùng trị tuyệt đối với returns.
Giá không dương ở returns được giữ để kiểm tra, không khẳng định là giá hoàn tiền hợp lệ về nghiệp vụ.



## 8. Exploratory Data Analysis

Các tính toán được thực thi trong `notebooks/01_eda.ipynb`; số liệu tổng hợp trong `eda_tables.json`.

### 01 missing values

![01_missing_values.png](figures/01_missing_values.png)

Customer ID thiếu ở **243,007 dòng (22.77%)**. Không suy đoán ID; việc loại giao dịch mua không định danh làm giảm phạm vi quan sát hành vi cá nhân.

### 02 cleaning summary

![02_cleaning_summary.png](figures/02_cleaning_summary.png)

Đối soát: **1,067,371 = 34,335 + 233,943 + 776,596 + 22,497**. Tỷ lệ giữ giao dịch mua là 72.76%; tỷ lệ này tính theo dòng mặt hàng, không phải tỷ lệ giữ khách.

### 03 monthly revenue

![03_monthly_revenue.png](figures/03_monthly_revenue.png)

Tổng giá trị mua là **17,068,582.74 GBP**, AOV là **466.43 GBP**. Tháng có tổng mua lớn nhất là 2010-11: 1,155,978.39 GBP. Dữ liệu kết thúc ở 09/12/2011; tháng cuối không đủ tháng. Đỉnh quan sát có thể phù hợp mùa mua sắm cuối năm, nhưng không xác lập quan hệ nhân quả.

### 04 monthly active customers

![04_monthly_active_customers.png](figures/04_monthly_active_customers.png)

Số khách hoạt động theo tháng nằm trong khoảng **614–1,660**. Một khách có thể xuất hiện trong nhiều tháng; không cộng số khách tháng để suy ra tổng khách duy nhất.

### 05 top countries by revenue

![05_top_countries_by_revenue.png](figures/05_top_countries_by_revenue.png)

**United Kingdom chiếm 83.71%** tổng giá trị mua sạch. Hành vi toàn tập vì vậy chịu ảnh hưởng lớn từ thị trường này; chưa thể khái quát cho mọi thị trường.

### 06 top products by quantity

![06_top_products_by_quantity.png](figures/06_top_products_by_quantity.png)

Mã **84077** đứng đầu theo Units: **105,185.00**; được 482 khách mua trong 920 hóa đơn. Thứ hạng theo số lượng và giá trị phản ánh hai khía cạnh khác nhau, không phải mức rủi ro churn sản phẩm.

### 07 top products by revenue

![07_top_products_by_revenue.png](figures/07_top_products_by_revenue.png)

Mã **22423** đứng đầu theo GBP: **277,656.25**; được 1,314 khách mua trong 3,317 hóa đơn. Thứ hạng theo số lượng và giá trị phản ánh hai khía cạnh khác nhau, không phải mức rủi ro churn sản phẩm.

### 08 customer purchase frequency

![08_customer_purchase_frequency.png](figures/08_customer_purchase_frequency.png)

Có **1,618 khách chỉ một hóa đơn**, **4,234 khách mua nhiều hóa đơn (72.35%)**. Trung vị là 3 hóa đơn/khách. Tỷ lệ này dùng toàn kỳ quan sát, phụ thuộc thời điểm khách xuất hiện và chưa thể diễn giải là tỷ lệ giữ chân tương lai.

### 09 purchase gap distribution

![09_purchase_gap_distribution.png](figures/09_purchase_gap_distribution.png)

Trên **27,026 khoảng cách** từ 4,179 khách có ít nhất hai ngày mua, trung vị là **32.0 ngày**, P95 là **221.0 ngày**; **50.95% khoảng cách trên 30 ngày**. Một khoảng không mua 30 ngày có thể nằm trong chu kỳ mua quan sát; TV2 cần giữ nguyên định nghĩa nhãn của nhóm và phân biệt nhãn không mua trong kỳ với rời bỏ vĩnh viễn.

### 10 product repurchase gap

![10_product_repurchase_gap.png](figures/10_product_repurchase_gap.png)

Có **480,988 cặp khách–sản phẩm**; **121,325 cặp (25.22%)** có ít nhất hai hóa đơn. Trung vị khoảng cách mua cùng mã là **58.0 ngày**. Khách không mua lại một sản phẩm vẫn có thể đang mua sản phẩm khác tại cửa hàng; hai trạng thái không đồng nghĩa.

### 11 monthly returns

![11_monthly_returns.png](figures/11_monthly_returns.png)

Returns có **22,497 dòng**, gồm **8,292 hóa đơn tiền tố C**, và **4,107 dòng thiếu khách hàng**. Tổng giá trị có dấu là -1,462,050.61 GBP. Đây là tổng sự kiện hủy/điều chỉnh; không cộng vào lượt mua, không coi mọi dòng là một lần hủy và không tự ghép với hóa đơn gốc.

### 12 outlier distributions

![12_outlier_distributions.png](figures/12_outlier_distributions.png)

Có **51,077 dòng quantity ngoài 1,5 IQR**; quantity lớn nhất là **80,995**, đơn giá lớn nhất **649.50 GBP**. Dữ liệu có thể chứa mua buôn; ngưỡng thống kê không đủ để kết luận bản ghi sai. Boxplot ẩn điểm ngoài râu để dễ đọc, histogram vẫn dùng toàn bộ dữ liệu và các điểm không bị xóa khỏi Parquet.

### Bảng giá trị mua và hoạt động theo tháng

| month | purchase_amount_gbp | active_customers | orders | observed_purchase_days |
| --- | --- | --- | --- | --- |
| 2009-12 | 677,916.07 | 951 | 1,497 | 21 |
| 2010-01 | 533,712.982 | 701 | 959 | 24 |
| 2010-02 | 497,937.576 | 771 | 1,093 | 24 |
| 2010-03 | 665,973.671 | 1,051 | 1,509 | 27 |
| 2010-04 | 585,127.432 | 939 | 1,315 | 23 |
| 2010-05 | 592,734.13 | 965 | 1,365 | 24 |
| 2010-06 | 628,809.4 | 1,034 | 1,479 | 26 |
| 2010-07 | 581,487.96 | 924 | 1,362 | 26 |
| 2010-08 | 594,561.17 | 910 | 1,276 | 26 |
| 2010-09 | 805,544.811 | 1,136 | 1,659 | 26 |
| 2010-10 | 1,011,571.5 | 1,492 | 2,108 | 26 |
| 2010-11 | 1,155,978.392 | 1,606 | 2,570 | 26 |
| 2010-12 | 565,199.56 | 884 | 1,394 | 20 |
| 2011-01 | 562,682.91 | 739 | 983 | 24 |
| 2011-02 | 442,293.59 | 757 | 992 | 24 |
| 2011-03 | 583,143.85 | 973 | 1,312 | 27 |
| 2011-04 | 454,440.881 | 853 | 1,139 | 21 |
| 2011-05 | 659,242.49 | 1,054 | 1,544 | 25 |
| 2011-06 | 653,264.92 | 990 | 1,390 | 26 |
| 2011-07 | 591,603.791 | 946 | 1,321 | 26 |
| 2011-08 | 635,514.38 | 933 | 1,267 | 26 |
| 2011-09 | 938,752.631 | 1,259 | 1,739 | 26 |
| 2011-10 | 1,002,326.56 | 1,361 | 1,903 | 26 |
| 2011-11 | 1,136,534 | 1,660 | 2,642 | 26 |
| 2011-12 | 512,228.08 | 614 | 776 | 8 |

### Top quốc gia

| country | purchase_amount_gbp | customers | invoices |
| --- | --- | --- | --- |
| United Kingdom | 14,288,773.516 | 5,334 | 33,361 |
| EIRE | 586,626.08 | 3 | 528 |
| Netherlands | 549,773.41 | 22 | 216 |
| Germany | 383,289.001 | 107 | 753 |
| France | 309,403.16 | 93 | 590 |
| Australia | 167,800.01 | 15 | 89 |
| Spain | 97,766.75 | 38 | 144 |
| Switzerland | 93,400.94 | 22 | 82 |
| Sweden | 86,045.14 | 19 | 98 |
| Denmark | 67,422.69 | 12 | 42 |

### Tần suất mua

| customers | single_invoice_customers | repeat_customers | repeat_rate | distribution |
| --- | --- | --- | --- | --- |
| 5,852 | 1,618 | 4,234 | 0.723513 | {"count": 5852.0, "mean": 6.253246753246753, "std": 12.749286180879977, "min": 1.0, "25%": 1.0, "50%": 3.0, "75%": 7.0, "90%": 13.0, "95%": 20.0, "99%": 46.0, "max": 373.0, "iqr_lower": -8.0, "iqr_upper": 16.0, "outside_1_5_iqr": 424, "top_5": [373, 322, 211, 207, 203]} |

### Purchase gap

| distribution_days | band_rates | eligible_customers |
| --- | --- | --- |
| {"count": 27026.0, "mean": 59.28824095315622, "std": 78.28663021260607, "min": 1.0, "25%": 13.0, "50%": 32.0, "75%": 70.0, "90%": 148.0, "95%": 221.0, "99%": 377.0, "max": 714.0, "iqr_lower": -72.5, "iqr_upper": 155.5, "outside_1_5_iqr": 2486, "top_5": [714.0, 701.0, 691.0, 687.0, 686.0]} | {"<=30": 0.49045363723821506, "(30,60]": 0.2179752830607563, "(60,90]": 0.09753570635684156, ">90": 0.19403537334418708} | 4,179 |

Khoảng cách tính giữa ngày mua khác nhau; tỷ lệ tính trên khoảng cách hoàn tất, không trên toàn bộ khách.

### Mua lại cùng sản phẩm

| observed_pairs | pairs_two_or_more_invoices | pairs_three_or_more_invoices | repeat_pair_rate | gap_days | min_product_customers_for_rate_comparison |
| --- | --- | --- | --- | --- | --- |
| 480,988 | 121,325 | 55,220 | 0.252241 | {"count": 278532.0, "mean": 100.15134347220427, "std": 109.3393077433601, "min": 1.0, "25%": 25.0, "50%": 58.0, "75%": 133.0, "90%": 264.0, "95%": 348.0, "99%": 481.0, "max": 736.0, "iqr_lower": -137.0, "iqr_upper": 295.0, "outside_1_5_iqr": 22353, "top_5": [736.0, 735.0, 733.0, 733.0, 733.0]} | 20 |

Tỷ lệ từng sản phẩm = khách mua mã đó ở >=2 hóa đơn / toàn bộ khách mua mã đó; bảng so sánh dùng >=20 khách.

### Returns và ngoại lệ

| Metric | Value |
| --- | --- |
| rows | 22,497 |
| C_invoices | 8,292 |
| identified_customers | 2,572 |
| anomalies | {"C_positive_quantity": 1, "C_zero_quantity": 0, "non_C_negative_quantity": 3393, "zero_price": 3393, "negative_price": 0, "missing_customer": 4107} |
| signed_amount_gbp | -1,462,050.61 |
| top_negative_products | {"23843": -80995, "23166": -74494, "84016": -20959, "23005": -19201, "20852": -18800, "22126": -16400, "22197": -11024, "84347": -10121, "22759": -9953, "16235": -9133} |

| index | count | mean | std | min | 25% | 50% | 75% | 90% | 95% | 99% | max | iqr_lower | iqr_upper | outside_1_5_iqr | top_5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Quantity (units) | 776,596 | 13.51894 | 146.094921 | 1 | 2 | 6 | 12 | 24 | 36 | 144 | 80,995 | -13 | 27 | 51,077 | [80995, 74215, 19152, 12960, 12960] |
| Unit price (GBP) | 776,596 | 2.934497 | 4.29358 | 0.001 | 1.25 | 1.95 | 3.75 | 6.75 | 8.5 | 12.75 | 649.5 | -2.5 | 7.5 | 63,131 | [649.5, 649.5, 295.0, 295.0, 295.0] |
| Line amount (GBP) | 776,596 | 21.978716 | 225.930243 | 0.001 | 4.95 | 12.45 | 19.8 | 35.4 | 67.5 | 201.6 | 168,469.6 | -17.325 | 42.075 | 62,197 | [168469.6, 77183.6, 38970.0, 15818.4, 8925.0] |
| Order amount (GBP) | 36,594 | 466.431184 | 1,358.869318 | 0.38 | 158.63 | 302.55 | 473.88 | 824.553 | 1,215.652 | 3,528.0238 | 168,469.6 | -314.245 | 946.755 | 2,861 | [168469.6, 77183.6, 44051.6, 38970.0, 33167.799999999996] |
| Invoices/customer | 5,852 | 6.253247 | 12.749286 | 1 | 1 | 3 | 7 | 13 | 20 | 46 | 373 | -8 | 16 | 424 | [373, 322, 211, 207, 203] |
| Customer spending (GBP) | 5,852 | 2,916.709285 | 14,306.865866 | 2.95 | 339.575 | 856.02 | 2,241.03 | 5,392.771 | 9,270.2705 | 28,631.0814 | 580,987.04 | -2,512.6075 | 5,093.2125 | 619 | [580987.04, 526751.52, 303069.88, 272252.79, 244784.25] |

### Consistency cấp hóa đơn sau làm sạch

| customer_conflicts | time_conflicts | order_key | order_count | distinct_invoice_ids |
| --- | --- | --- | --- | --- |
| 0 | 64 | ["customer_id", "invoice_id"] | 36,594 | 36,594 |

Nếu invoice_id thuộc nhiều khách, thống kê đơn dùng (customer_id, invoice_id). 
Nếu có nhiều timestamp trên cùng khóa đơn, thời điểm đại diện là min trong EDA; tháng giá trị mua vẫn dựa trên từng dòng.
Không sửa dữ liệu bàn giao để che xung đột. AOV dùng distinct invoice_id khi không xung đột khách; nếu có thì công bố khóa ghép.

AOV hiện tại: 466.43 GBP, mẫu số 36,594 distinct invoice_id.



## 9. Key Findings

### Thiếu định danh giới hạn quan sát

**Observation / Evidence:** 243,007/1,067,371 dòng thiếu Customer ID (22.77%).

**Interpretation:** Không thể gắn những dòng này vào lịch sử cá nhân một cách đáng tin cậy.

**Implication:** TV2 dùng lịch sử định danh; TV5 phân biệt tổng mua sạch với doanh thu toàn doanh nghiệp.

**Limitation:** Không biết các dòng thiếu ID thuộc khách mới hay khách đã xuất hiện.

### Mua lại là hành vi phổ biến trong tập định danh

**Observation / Evidence:** 4,234/5,852 khách có nhiều hóa đơn (72.35%); trung vị 3 hóa đơn.

**Interpretation:** Nhiều khách có lịch sử đủ để khảo sát chu kỳ mua.

**Implication:** Frequency phải đếm hóa đơn khác nhau thay vì dòng mặt hàng.

**Limitation:** Thời gian được quan sát của mỗi khách khác nhau; đây không phải tỷ lệ giữ chân.

### Chu kỳ mua vượt 30 ngày vẫn xuất hiện

**Observation / Evidence:** Median gap 32.0 ngày; P95 221.0 ngày; 50.95% khoảng cách >30 ngày.

**Interpretation:** Không mua 30 ngày có thể xảy ra trước một lần mua lại quan sát được.

**Implication:** TV2 diễn giải thận trọng nhãn không mua trong kỳ và giữ quy ước 90/30 của nhóm.

**Limitation:** Chỉ đo được khoảng cách hoàn tất ở khách đã mua lại; bị giới hạn biên quan sát.

### Thị trường tập trung

**Observation / Evidence:** United Kingdom đóng góp 83.71% tổng giá trị mua sạch.

**Interpretation:** Thống kê tổng thể chịu trọng số lớn từ thị trường chính.

**Implication:** Khi diễn giải kết quả các module sau cần xem phạm vi thị trường.

**Limitation:** Country không phải bằng chứng về quốc tịch hay nguyên nhân hành vi.

### Giá trị mua có đỉnh theo thời gian

**Observation / Evidence:** 2010-11 có giá trị lớn nhất 1,155,978.39 GBP; tổng kỳ 17,068,582.74 GBP.

**Interpretation:** Có biến động thời gian cần tính đến khi đọc hành vi.

**Implication:** TV2 tránh dùng thống kê toàn kỳ cho một thời điểm quá khứ.

**Limitation:** Chỉ khoảng hai năm dữ liệu; kỳ cuối chưa đủ tháng, không xác lập nguyên nhân hay mùa vụ bền vững.

### Mua lại sản phẩm khác với quay lại cửa hàng

**Observation / Evidence:** 121,325/480,988 cặp khách–sản phẩm có >=2 hóa đơn (25.22%); median gap cùng mã 58.0 ngày.

**Interpretation:** Khách có thể đổi sản phẩm mà vẫn tiếp tục mua tại cửa hàng.

**Implication:** TV3 giữ đúng khóa sản phẩm khi phân tích hành vi.

**Limitation:** Không tạo nhãn churn cấp sản phẩm; mặt hàng có thể hết hàng nhưng không có lịch sử tồn kho đầy đủ.

### Returns gồm nhiều loại sự kiện

**Observation / Evidence:** 22,497 dòng; 8,292 hóa đơn C; 4,107 dòng thiếu ID; 3,393 dòng âm không có C.

**Interpretation:** Một số dòng có thể là điều chỉnh, không phải đơn mua mới hoặc khoản hoàn tiền đã thanh toán.

**Implication:** TV2 cần định nghĩa hóa đơn hủy thực sự trước khi tính cancel_count và loại ID thiếu.

**Limitation:** Không có khóa đáng tin cậy để ghép tất cả với hóa đơn gốc.

### Ngoại lệ cần giữ để bảo toàn hành vi

**Observation / Evidence:** 51,077 quantity ngoài 1,5 IQR; max 80,995; max dòng mua 168,469.60 GBP.

**Interpretation:** Giá trị cao có thể phù hợp hành vi mua buôn.

**Implication:** Bàn giao giao dịch gốc hợp lệ; không scale/cap trong preprocessing.

**Limitation:** Ngưỡng IQR chỉ là cờ thống kê; không có xác nhận từng giao dịch từ doanh nghiệp.



## 10. Limitations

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



## 11. Testing and Validation

JUnit thực tế: `{"total": 51, "passed": 51, "failed": 0, "skipped": 0}`; xem `test_results.xml`.
Kiểm thử bao phủ schema, ID/null, trùng, C/c, quantity âm/0/phân số/overflow,
giá 0/âm/NaN/infinity, ngày sai, ID thiếu ở hai nhánh, outlier, mã đặc biệt,
đối soát, nguồn không chồng lấn, Parquet round-trip, samples và pipeline workbook nhỏ.
Fixture giả chỉ tồn tại trong unit tests với tmp_path; artifacts thực tế lấy từ workbook.

Pipeline toàn bộ dữ liệu: schema=True,
đối soát=True, round-trip=True,
raw không đổi=True.

Reproducibility thực tế: `{"passed": true, "complete_pipeline_runs_compared": 2, "exact_frame_equality": true, "schema_equality": true, "quality_report_equality": true, "raw_unchanged": true, "raw_sha256": "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980", "content_sha256": {"transactions": "a8b5f2184fcaddeaf505835edb3cb8cd6310d925687eb67e4c6c35500e6f677c", "returns": "fd2d2cad902c46077cba90bfdf5340f35da4aabf8c7cfd74e0319b6ce4be50d5"}}`.
Chạy lại toàn pipeline, so sánh DataFrame chính xác, schema, toàn bộ quality report và checksum raw;
không yêu cầu Parquet giống từng byte giữa các phiên bản thư viện.

Kiểm chứng cuối notebook/artifacts: `{"passed": true, "unit_tests": {"total": 51, "passed": 51, "failed": 0, "skipped": 0}, "schema": true, "row_reconciliation": true, "parquet_round_trip": true, "sample_full_customer_history": true, "raw_unchanged": true, "reproducibility": true, "notebook_executed": true, "notebook_code_cells": 14, "notebook_error_outputs": 0, "notebook_image_outputs": 12, "png_figures": 12, "notebook_sha256": "39f88587e7e86606bfa4180bd2e1517b766c1a22ec6ca0614650361126164f79", "content_sha256": {"transactions": "a8b5f2184fcaddeaf505835edb3cb8cd6310d925687eb67e4c6c35500e6f677c", "returns": "fd2d2cad902c46077cba90bfdf5340f35da4aabf8c7cfd74e0319b6ce4be50d5"}}`.
Kết quả của các cell phân tích và hình được lưu trong notebook đã thực thi.
Không ghi PASS cho kiểm tra chưa chạy; bản báo cáo cuối được cập nhật sau khi kiểm tra notebook đã lưu.

SHA-256 raw trước/sau: `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.



## 12. Reproduction Guide

Python thực tế: **3.12.10**, Windows PowerShell. Các đường dẫn trong code dùng pathlib,
mặc định lấy project root theo vị trí module. Không hardcode ổ đĩa. Không thay Python hệ thống.
Môi trường `.venv` là cục bộ; không chuyển nguyên venv sang máy khác, hãy tạo lại.

| Dependency | Version |
| --- | --- |
| python | 3.12.10 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| openpyxl | 3.1.5 |
| pyarrow | 26.0.1 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| jupyter | 1.1.1 |
| ipykernel | 7.4.0 |
| nbformat | 5.11.1 |
| nbconvert | 7.17.2 |
| pytest | 9.2.0 |

Đặt workbook ở `data/raw/online_retail_II.xlsx`. Từ project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r reports/dependencies-tv1.txt
.\.venv\Scripts\python.exe -m pytest tests/test_preprocessing.py -q --junitxml=reports/test_results.xml
.\.venv\Scripts\python.exe -m src.data.preprocessing
.\.venv\Scripts\python.exe -m src.data.preprocessing --input data/raw/online_retail_II.xlsx --output-dir data/processed --report-dir reports
.\.venv\Scripts\python.exe -m src.data.verify_reproducibility
.\.venv\Scripts\python.exe -m src.data.build_eda_notebook
.\.venv\Scripts\python.exe -m src.data.execute_eda
.\.venv\Scripts\python.exe -m src.data.verify_delivery
```

Hai lệnh preprocessing phía trên minh họa mặc định và CLI; chỉ cần một lệnh cho mỗi lần chạy.
`execute_eda` dùng kernelspec cục bộ trong `.venv/share/jupyter/kernels/tv1-local`, trỏ đúng Python đang chạy,
không đăng ký kernel vào tài khoản toàn hệ thống. Script xác định đường dẫn runtime cục bộ.
Notebook có thể mở bằng `.\.venv\Scripts\python.exe -m jupyter lab notebooks/01_eda.ipynb`;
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



## 13. Data Handover

### File chính

| File | Rows | Bytes | Start | End |
| --- | --- | --- | --- | --- |
| data/processed/transactions.parquet | 776,596 | 6,245,240 | 2009-12-01T07:45:00 | 2011-12-09T12:50:00 |
| data/processed/returns.parquet | 22,497 | 480,955 | 2009-12-01T10:33:00 | 2011-12-09T11:58:00 |

Cả hai ở cấp dòng mặt hàng, cùng schema chín cột mục 7, GBP và thời gian naive.
`src/data/preprocessing.py` là logic làm sạch chính; notebook chỉ phân tích dữ liệu đã xác thực.
`reports/eda.md`, `data_quality.json`, `cleaning_log.csv`, `eda_tables.json` và 12 PNG là tài liệu đối chiếu.

### Mẫu tích hợp

Chọn 100 khách từ danh sách ID đã sắp xếp của hợp hai tập, RNG seed 42,
không hoàn lại; giữ **toàn bộ lịch sử sạch** của cùng tập ID trong transactions và returns.
Mẫu không chứa returns thiếu ID vì không thể gắn vào khách được chọn; không đại diện thống kê cho toàn tập.
ID được chọn ghi trong `data_quality.json: samples.customer_ids`.

| File | Rows | Bytes |
| --- | --- | --- |
| data/processed/samples/transactions_sample.parquet | 11,520 | 145,455 |
| data/processed/samples/returns_sample.parquet | 233 | 14,878 |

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



## 14. References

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

