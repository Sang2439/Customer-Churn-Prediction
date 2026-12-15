"""Trang 1 - Overview: quy mô dữ liệu, EDA (TV1), snapshot và tỷ lệ churn theo tháng."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app import common as c


def render() -> None:
    st.title("Tổng quan khách hàng & churn")
    st.caption(
        "Dữ liệu UCI Online Retail II. **Churn = không có lượt mua hợp lệ "
        "nào trong 30 ngày sau ngày xét** (snapshot đầu mỗi tháng, khách đã mua trong 90 ngày trước đó)."
    )

    seg = c.require("segments")
    scores, notes = _safe_scores()
    c.show_notes(notes)

    snapshot = c.snapshot_selector(seg, key="overview_snapshot")
    current = seg.loc[seg["snapshot_date"].eq(snapshot)]
    labeled = current["churn"].notna()
    scored = scores.loc[scores["snapshot_date"].eq(snapshot)] if scores is not None else None

    cols = st.columns(4)
    cols[0].metric("Khách hoạt động tại snapshot", c.fmt_int(len(current)),
                   help="Mỗi khách xuất hiện một lần tại một snapshot (khóa customer_id + snapshot_date).")
    cols[1].metric("Chi tiêu 90 ngày (trung vị)", c.fmt_gbp(current["monetary"].median()))
    if labeled.any():
        cols[2].metric("Tỷ lệ churn thực tế", c.fmt_pct(current.loc[labeled, "churn"].mean()),
                       help="Tính trên các dòng đã có nhãn.")
    else:
        cols[2].metric("Tỷ lệ churn thực tế", "Chưa có nhãn",
                       help="Snapshot này chưa đủ 30 ngày tương lai nên không có nhãn. Không hiển thị 0%.")
    if scored is not None and not scored.empty:
        cols[3].metric("Xác suất churn dự đoán (TB)", c.fmt_pct(scored["churn_probability"].mean()),
                       help="Trung bình điểm của mô hình cho các khách tại snapshot.")
    else:
        cols[3].metric("Xác suất churn dự đoán (TB)", "—",
                       help="Chỉ có điểm dự đoán cho các tháng test và snapshot cuối.")

    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(_snapshot_trend(seg, snapshot), width="stretch")
    with right:
        st.plotly_chart(_cluster_share(current), width="stretch")

    st.divider()
    st.subheader("Dữ liệu và kết quả EDA")
    _eda_section()


def _safe_scores():
    try:
        return c.load_scores()
    except c.ArtifactError as exc:
        st.warning(f"Chưa có điểm dự đoán churn: {exc}")
        return None, []


def _snapshot_trend(seg: pd.DataFrame, selected: pd.Timestamp) -> go.Figure:
    monthly = seg.groupby("snapshot_date").agg(customers=("customer_id", "size"),
                                               churn_rate=("churn", "mean")).reset_index()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=monthly["snapshot_date"], y=monthly["customers"], name="Khách hoạt động",
                marker_color=["#f59e0b" if d == selected else "#94a3b8" for d in monthly["snapshot_date"]],
                secondary_y=False)
    fig.add_scatter(x=monthly["snapshot_date"], y=monthly["churn_rate"], name="Tỷ lệ churn thực tế",
                    mode="lines+markers", line={"color": "#2563eb"}, connectgaps=False,
                    hovertemplate="%{y:.1%}<extra>Tỷ lệ churn</extra>", secondary_y=True)
    fig.update_yaxes(title_text="Số khách", secondary_y=False)
    fig.update_yaxes(title_text="Tỷ lệ churn", tickformat=".0%", range=[0, 1], secondary_y=True)
    fig.update_layout(title="Khách hoạt động và tỷ lệ churn theo snapshot",
                      height=380, margin={"t": 60, "b": 30}, legend={"orientation": "h", "y": -0.2})
    return fig


def _cluster_share(current: pd.DataFrame) -> go.Figure:
    counts = current.groupby("cluster").size().reset_index(name="n")
    counts["Cụm"] = counts["cluster"].map(c.cluster_name)
    colors = c.cluster_colors(current["cluster"])
    fig = go.Figure(go.Pie(labels=counts["Cụm"], values=counts["n"], hole=0.55,
                           marker={"colors": [colors[x] for x in counts["Cụm"]]},
                           textinfo="label+percent"))
    fig.update_layout(title="Cơ cấu phân khúc tại snapshot", height=380, margin={"t": 60, "b": 30},
                      showlegend=False)
    return fig


def _eda_section() -> None:
    quality = c.load_json("reports/data_quality.json")
    tables = c.load_json("reports/eda_tables.json")
    if not tables:
        st.info("Chưa có `reports/eda_tables.json`  nên chưa hiển thị phần EDA.")
        return

    raw_rows = (quality or {}).get("raw", {}).get("rows")
    revenue = tables.get("revenue", {})
    freq = tables.get("purchase_frequency", {})
    cols = st.columns(4)
    cols[0].metric("Dòng dữ liệu thô", c.fmt_int(raw_rows) if raw_rows else "—")
    cols[1].metric("Đơn hàng mua hợp lệ", c.fmt_int(tables.get("invoice_consistency", {}).get("order_count")))
    cols[2].metric("Giá trị mua hợp lệ (GBP)", c.fmt_gbp(revenue.get("gross_purchase_amount_gbp")),
                   help="Chỉ gồm giao dịch mua có định danh khách; không phải doanh thu toàn doanh nghiệp.")
    cols[3].metric("Khách mua lặp lại", c.fmt_pct(freq.get("repeat_rate")),
                   help="Tỷ lệ khách có từ 2 hóa đơn trở lên trong toàn kỳ.")
    st.caption("Giá trị mua chỉ tính các dòng có Customer ID (khoảng 22,8% dòng thô thiếu ID), "
               "nên không đồng nhất với doanh thu của doanh nghiệp.")

    monthly = pd.DataFrame(tables.get("monthly", []))
    if not monthly.empty:
        monthly = monthly.assign(month=pd.PeriodIndex(monthly["month"], freq="M").to_timestamp())
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_bar(x=monthly["month"], y=monthly["purchase_amount_gbp"], name="Giá trị mua (GBP)",
                    marker_color="#94a3b8", secondary_y=False)
        fig.add_scatter(x=monthly["month"], y=monthly["active_customers"], name="Khách mua trong tháng",
                        mode="lines+markers", line={"color": "#2563eb"}, secondary_y=True)
        fig.update_yaxes(title_text="GBP", secondary_y=False)
        fig.update_yaxes(title_text="Số khách", secondary_y=True)
        fig.update_layout(title="Giá trị mua và số khách theo tháng lịch (12/2011 chỉ đến ngày 09)",
                          height=360, margin={"t": 60, "b": 30}, legend={"orientation": "h", "y": -0.2})
        st.plotly_chart(fig, width="stretch")

    findings = tables.get("findings", [])
    if findings:
        with st.expander("Phát hiện chính từ EDA"):
            for item in findings:
                st.markdown(f"**{item.get('title', '')}**  \n{item.get('evidence', '')} "
                            f"{item.get('interpretation', '')}")
                if item.get("limitation"):
                    st.caption(f"Giới hạn: {item['limitation']}")

    notes = tables.get("figure_notes", {})
    gallery = [n for n in ["03_monthly_revenue.png", "05_top_countries_by_revenue.png",
                           "08_customer_purchase_frequency.png", "09_purchase_gap_distribution.png"]
               if c.figure_path(n)]
    if gallery:
        with st.expander("Biểu đồ EDA gốc"):
            for name in gallery:
                st.image(str(c.figure_path(name)), caption=notes.get(name, name).replace("**", ""))
