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
│   ├── 07_churn_prediction.ipynb   # Huấn luyện và so sánh các mô hình dự đoán rời bỏ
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
