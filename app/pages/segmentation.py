"""Trang 2 - Segmentation: phân cụm RFM + K-Means (TV3)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import common as c


def render() -> None:
    st.title("Phân khúc khách hàng (RFM + K-Means)")
    st.caption("K-Means trên recency/frequency/monetary (log1p + chuẩn hóa), fit chỉ trên train. "
               "Mã cụm chỉ là định danh, **không có thứ tự tốt/xấu**.")

    seg = c.require("segments")
    profiles = c.optional("profiles", "Chưa hiển thị được bảng hồ sơ cụm.")
    descriptions = c.cluster_descriptions(seg)
    colors = c.cluster_colors(seg["cluster"])

    snapshot = c.snapshot_selector(seg, key="seg_snapshot")
    current = seg.loc[seg["snapshot_date"].eq(snapshot)].copy()
    current["Cụm"] = current["cluster"].map(c.cluster_name)
    labeled_any = current["churn"].notna().any()

    summary = current.groupby("Cụm").agg(
        khach=("customer_id", "size"),
        recency=("recency", "median"), frequency=("frequency", "median"),
        monetary=("monetary", "median"), churn=("churn", "mean")).reset_index()
    summary["Tỷ trọng"] = summary["khach"] / summary["khach"].sum()
    table = pd.DataFrame({
        "Cụm": summary["Cụm"],
        "Số khách": summary["khach"].map(c.fmt_int),
        "Tỷ trọng": summary["Tỷ trọng"].map(c.fmt_pct),
        "Recency (trung vị, ngày)": summary["recency"].map(lambda x: c.fmt_num(x, 1)),
        "Frequency (trung vị)": summary["frequency"].map(lambda x: c.fmt_num(x, 1)),
        "Monetary (trung vị)": summary["monetary"].map(c.fmt_gbp),
        "Tỷ lệ churn thực tế": summary["churn"].map(c.fmt_pct) if labeled_any else "Chưa có nhãn",
    })
    st.subheader(f"Hồ sơ cụm tại snapshot {c.fmt_date(snapshot)}")
    st.dataframe(table, hide_index=True, width="stretch")
    for cluster, text in descriptions.items():
        st.markdown(f"- **{c.cluster_name(cluster)}**: {text}")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(_pca_scatter(current, colors), width="stretch")
    with right:
        st.plotly_chart(_churn_over_time(seg, colors), width="stretch")

    st.divider()
    st.subheader("Hồ sơ cụm theo tập dữ liệu")
    if profiles is not None:
        view = profiles.copy()
        view["Cụm"] = view["cluster"].map(c.cluster_name)
        view["Tỷ lệ churn"] = view["churn_rate"].map(c.fmt_pct)
        view.loc[view["labeled_rows"].eq(0), "Tỷ lệ churn"] = "Chưa có nhãn"
        st.dataframe(view[["split", "Cụm", "snapshot_rows", "unique_customers", "labeled_rows",
                           "Tỷ lệ churn", "recency_median", "frequency_median", "monetary_median",
                           "share_in_split"]].rename(columns={
            "split": "Tập", "snapshot_rows": "Dòng khách-tháng", "unique_customers": "Khách duy nhất",
            "labeled_rows": "Dòng có nhãn", "recency_median": "R trung vị", "frequency_median": "F trung vị",
            "monetary_median": "M trung vị", "share_in_split": "Tỷ trọng trong tập"}),
            hide_index=True, width="stretch")
        st.caption("Số khách duy nhất khác số dòng khách-tháng vì một khách xuất hiện ở nhiều tháng.")

    st.subheader("Vì sao chọn k = 2?")
    _k_selection()


def _pca_scatter(current: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    sample = current.sample(min(len(current), 4000), random_state=42)
    fig = px.scatter(sample, x="pca_1", y="pca_2", color="Cụm", color_discrete_map=colors, opacity=0.6,
                     hover_data={"customer_id": True, "recency": ":.1f", "frequency": True,
                                 "monetary": ":.0f", "pca_1": False, "pca_2": False})
    info = c.load_json("reports/clustering_summary.json") or {}
    var = info.get("pca_explained_variance_ratio")
    sub = f" (PC1 {c.fmt_pct(var[0])}, PC2 {c.fmt_pct(var[1])})" if var else ""
    fig.update_layout(title=f"PCA minh họa cụm{sub}", height=380, margin={"t": 60, "b": 30},
                      legend={"orientation": "h", "y": -0.2})
    return fig


def _churn_over_time(seg: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    lab = seg.loc[seg["churn"].notna()].copy()
    lab["Cụm"] = lab["cluster"].map(c.cluster_name)
    rate = lab.groupby(["snapshot_date", "Cụm"])["churn"].mean().reset_index()
    fig = px.line(rate, x="snapshot_date", y="churn", color="Cụm", color_discrete_map=colors, markers=True)
    fig.update_yaxes(tickformat=".0%", title="Tỷ lệ churn", range=[0, 1])
    fig.update_layout(title="Tỷ lệ churn thực tế theo cụm (chỉ snapshot đã có nhãn)", height=380,
                      margin={"t": 60, "b": 30}, legend={"orientation": "h", "y": -0.2})
    return fig


def _k_selection() -> None:
    scores = c.optional("cluster_scores", "Chưa hiển thị được bảng điểm k.")
    stability = c.optional("stability_summary")
    runs = c.optional("stability_runs")
    if scores is not None:
        cols = st.columns(2)
        fig = px.line(scores, x="k", y="silhouette", markers=True)
        fig.update_layout(title="Silhouette theo k (mẫu 5.000 dòng train)", height=300, margin={"t": 50})
        cols[0].plotly_chart(fig, width="stretch")
        fig = px.line(scores, x="k", y="inertia", markers=True)
        fig.update_layout(title="Inertia theo k (đọc elbow)", height=300, margin={"t": 50})
        cols[1].plotly_chart(fig, width="stretch")
    if stability is not None and runs is not None:
        st.caption(f"Độ ổn định qua {len(runs)} seed: k được chọn = "
                   f"{', '.join(map(str, sorted(runs['selected_k'].unique())))}; ARI tối thiểu so với mô hình "
                   f"chính = {c.fmt_num(runs['ari_vs_saved_model'].min(), 3)}.")
    st.caption("Silhouette đo độ tách cụm, không đo hiệu quả giữ chân. Các đề xuất hành động là giả thuyết "
               "chưa qua A/B test.")
