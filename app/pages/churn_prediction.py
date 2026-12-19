"""Trang 4 - Prediction & Insights: dự đoán churn 30 ngày (TV4) + gợi ý ưu tiên + insights."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app import common as c
from app.pages import insights

TIERS = [(0.10, "Ưu tiên cao"), (0.30, "Ưu tiên trung bình"), (1.01, "Theo dõi")]


def tier_of(percentile: float) -> str:
    return next(name for limit, name in TIERS if percentile <= limit)


def render() -> None:
    st.title("Dự đoán churn & gợi ý ưu tiên")
    st.caption("Xác suất = khả năng khách "
               "**không mua lại trong 30 ngày** sau ngày xét.")
    seg = c.require("segments")
    try:
        scores, notes = c.load_scores()
    except c.ArtifactError as exc:
        st.error(f"Không có điểm dự đoán: {exc}")
        st.info("Các tab Insights vẫn dùng được.")
        scores, notes = None, []
    c.show_notes(notes)

    tabs = st.tabs(["Theo khách hàng", "Danh sách ưu tiên", "Mô hình & độ tin cậy", "Insights & hành động", "SHAP & học liên tục"])
    with tabs[0]:
        _customer_tab(scores)
    with tabs[1]:
        _priority_tab(scores)
    with tabs[2]:
        _model_tab()
    with tabs[3]:
        insights.render_insights(seg)
    with tabs[4]:
        insights.render_replay()


def _pick_snapshot(scores: pd.DataFrame, key: str) -> pd.Timestamp:
    return c.snapshot_selector(scores, "Snapshot có điểm dự đoán", key=key)


def _customer_tab(scores: pd.DataFrame | None) -> None:
    if scores is None or scores.empty:
        st.warning("Chưa có điểm dự đoán để hiển thị.")
        return
    snapshot = _pick_snapshot(scores, "pred_snapshot_a")
    pool = scores.loc[scores["snapshot_date"].eq(snapshot)].sort_values("rank_in_snapshot")
    customer = st.selectbox("Khách hàng (sắp xếp theo rủi ro giảm dần)", pool["customer_id"].tolist(),
                            key="pred_customer")
    row = pool.loc[pool["customer_id"].eq(customer)].iloc[0]
    colors = c.cluster_colors(scores["cluster"])
    cname = c.cluster_name(row["cluster"])

    cols = st.columns(4)
    cols[0].metric("Xác suất churn", c.fmt_pct(row["churn_probability"]))
    cols[1].metric("Xếp hạng rủi ro", f"#{int(row['rank_in_snapshot'])}/{c.fmt_int(row['snapshot_size'])}",
                   help="1 = rủi ro cao nhất trong cùng snapshot.")
    cols[2].metric("Phân khúc", cname)
    cols[3].metric("Nhãn thực tế", c.actual_label(row["churn"]))
    tier = tier_of(row["risk_percentile"])
    st.markdown(f"**Mức ưu tiên (quy tắc của dashboard theo thứ hạng trong tháng): {tier}** "
                f"— top {c.fmt_pct(row['risk_percentile'], 0)} điểm rủi ro cao nhất.")
    flag = "vượt" if row["churn_prediction"] == 1 else "chưa vượt"
    st.caption(f"Điểm {c.fmt_num(row['churn_probability'], 3)} {flag} ngưỡng {c.fmt_num(row['threshold'], 3)} "
               "do TV4 chọn trên validation. Ngưỡng này đánh dấu phần lớn khách là churn, nên hãy dùng "
               "thứ hạng để ưu tiên thay vì chỉ dựa vào cờ nhị phân.")
    if pd.isna(row["churn"]):
        st.info("Snapshot này chưa đủ 30 ngày tương lai nên **chưa có nhãn**; không so sánh với thực tế.")

    left, right = st.columns(2)
    with left:
        st.subheader("Đặc trưng của khách")
        detail = pd.DataFrame({"Đặc trưng": [c.FEATURE_LABELS[f] for f in c.FEATURES],
                               "Giá trị": [row[f] for f in c.FEATURES],
                               "Trung vị snapshot": [pool[f].median() for f in c.FEATURES]})
        detail["Giá trị"] = detail["Giá trị"].map(lambda x: c.fmt_num(x, 1))
        detail["Trung vị snapshot"] = detail["Trung vị snapshot"].map(lambda x: c.fmt_num(x, 1))
        st.dataframe(detail, hide_index=True, width="stretch")
    with right:
        st.subheader("Vì sao mô hình cho điểm này?")
        _explain(row)

    if st.checkbox("Xem SHAP Waterfall cho khách hàng này", key="show_waterfall"):
        try:
            import matplotlib.pyplot as plt
            from src.models.replay_plots import waterfall

            fig = waterfall(c.load_model(), pd.DataFrame([row[c.FEATURES]]))
            st.pyplot(fig, width="content")
            plt.close(fig)
            st.caption("Đọc từ dưới lên. Đỏ tăng và xanh giảm log-odds so với giá trị nền. "
                       "Áp dụng sigmoid cho f(x) để nhận xác suất churn. NaN biểu thị dữ liệu thiếu.")
        except (ImportError, OSError, ValueError, c.ArtifactError) as exc:
            st.warning(f"Không thể vẽ Waterfall cho khách hàng này. {exc}")

    actions = c.optional("segment_actions")
    if actions is not None:
        match = actions.loc[actions["cluster"].eq(row["cluster"])]
        if not match.empty:
            st.success(f"**Gợi ý cho {cname}**: "
                       f"{match.iloc[0]['action']}  \n*Chỉ tiêu đánh giá:* {match.iloc[0]['evaluation_kpi']}")


def _explain(row: pd.Series) -> None:
    try:
        model = c.load_model()
        exp = c.explain_rows(model, pd.DataFrame([row[c.FEATURES]]).astype(float))
    except Exception as exc:  # thiếu mô hình / sai phiên bản thư viện
        st.info(f"Không tính được giải thích cho từng khách ({exc}). Xem độ quan trọng chung ở tab Mô hình.")
        return
    exp["Đặc trưng"] = exp["feature"].map(c.FEATURE_LABELS)
    exp = exp.reindex(exp["contribution"].abs().sort_values(ascending=False).index).head(6)
    exp["Hướng"] = exp["contribution"].map(lambda v: "Tăng rủi ro" if v > 0 else "Giảm rủi ro")
    fig = px.bar(exp.iloc[::-1], x="contribution", y="Đặc trưng", orientation="h", color="Hướng",
                 color_discrete_map={"Tăng rủi ro": "#ef4444", "Giảm rủi ro": "#10b981"})
    fig.update_layout(height=340, margin={"t": 20, "l": 10}, legend={"orientation": "h", "y": -0.25},
                      xaxis_title="Đóng góp (log-odds) so với mức nền của mô hình", yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.caption("TreeSHAP của XGBoost, đóng góp theo log-odds. Giải thích cách mô hình dùng dữ liệu, "
               "không xác định nguyên nhân khiến khách ngừng mua.")


def _priority_tab(scores: pd.DataFrame | None) -> None:
    if scores is None or scores.empty:
        st.warning("Chưa có điểm dự đoán để lập danh sách.")
        return
    snapshot = _pick_snapshot(scores, "pred_snapshot_b")
    pool = scores.loc[scores["snapshot_date"].eq(snapshot)].copy()
    cols = st.columns(3)
    top_pct = cols[0].slider("Liên hệ top (%) điểm cao nhất", 1, 50, 10)
    order = cols[1].radio("Cách xếp hạng", ["Xác suất churn", "Xác suất × chi tiêu 90 ngày (heuristic)"],
                          help="TV4 khuyến nghị xếp theo điểm rủi ro. Phương án thứ hai là quy tắc của "
                               "dashboard, chưa được kiểm chứng.")
    cluster_filter = cols[2].multiselect("Lọc cụm", sorted(pool["cluster"].unique()),
                                         format_func=c.cluster_name)
    if order.startswith("Xác suất ×"):
        pool["priority_score"] = pool["churn_probability"] * pool["monetary"]
        pool = pool.sort_values("priority_score", ascending=False)
    else:
        pool = pool.sort_values("churn_probability", ascending=False)
    k = max(1, int(round(len(pool) * top_pct / 100)))
    chosen = pool.head(k)
    if cluster_filter:
        chosen = chosen.loc[chosen["cluster"].isin(cluster_filter)]

    labeled = chosen["churn"].notna()
    m = st.columns(3)
    m[0].metric("Số khách trong danh sách", c.fmt_int(len(chosen)))
    m[1].metric("Xác suất churn trung bình", c.fmt_pct(chosen["churn_probability"].mean()))
    if pool["churn"].notna().any() and labeled.any():
        base = pool["churn"].mean()
        m[2].metric("Churn thực tế trong danh sách", c.fmt_pct(chosen.loc[labeled, "churn"].mean()),
                    delta=f"nền {c.fmt_pct(base)}", delta_color="off")
    else:
        m[2].metric("Churn thực tế trong danh sách", "Chưa có nhãn")

    table = chosen[["customer_id", "cluster", "churn_probability", "rank_in_snapshot", "recency", "frequency",
                    "monetary", "orders_last_30_days", "churn"]].copy()
    table["Mức ưu tiên"] = chosen["risk_percentile"].map(tier_of)
    table["cluster"] = table["cluster"].map(c.cluster_name)
    table["churn"] = table["churn"].map(c.actual_label)
    table = table.rename(columns={
        "customer_id": "Mã khách", "cluster": "Cụm", "churn_probability": "Xác suất churn",
        "rank_in_snapshot": "Hạng rủi ro", "recency": "Recency", "frequency": "Frequency",
        "monetary": "Monetary", "orders_last_30_days": "Hóa đơn 30 ngày", "churn": "Nhãn thực tế"})
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Xác suất churn": st.column_config.ProgressColumn(
                     format="%.2f", min_value=0.0, max_value=1.0)})
    st.download_button("Tải danh sách (CSV)", table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"priority_{pd.Timestamp(snapshot):%Y-%m-%d}.csv", mime="text/csv")
    metrics = c.optional("metrics")
    if metrics is not None:
        sel = metrics.loc[metrics["selected"].astype(str).eq("True") & metrics["split"].eq("test")]
        if not sel.empty:
            r = sel.iloc[0]
            st.caption(f"Độ tin cậy xếp hạng (test, toàn bộ 3 tháng): top 5% / 10% / 20% điểm cao nhất bao gồm "
                       f"{c.fmt_pct(r['recall_top_5pct'])} / {c.fmt_pct(r['recall_top_10pct'])} / "
                       f"{c.fmt_pct(r['recall_top_20pct'])} số ca churn. Tỷ lệ churn nền cao "
                       f"({c.fmt_pct(r['churn_rate'])}) nên lợi thế so với chọn ngẫu nhiên là khiêm tốn.")


def _model_tab() -> None:
    metrics = c.optional("metrics", "Chưa hiển thị được chỉ số mô hình.")
    importance = c.optional("importance", "Chưa hiển thị được độ quan trọng của biến.")
    if metrics is not None:
        test = metrics.loc[metrics["split"].eq("test") & metrics["features"].eq("RFM+behavior")].copy()
        view = test[["model", "config", "precision", "recall", "f1", "roc_auc", "average_precision",
                     "recall_top_10pct"]]
        st.subheader("Kết quả trên tập test")
        st.dataframe(view.rename(columns={
            "model": "Mô hình", "config": "Cấu hình", "precision": "Precision", "recall": "Recall", "f1": "F1",
            "roc_auc": "ROC-AUC", "average_precision": "AP", "recall_top_10pct": "Recall@10%"}),
            hide_index=True, width="stretch",
            column_config={k: st.column_config.NumberColumn(format="%.4f")
                           for k in ["Precision", "Recall", "F1", "ROC-AUC", "AP", "Recall@10%"]})
        sel = metrics.loc[metrics["selected"].astype(str).eq("True") & metrics["split"].eq("test")]
        if not sel.empty:
            r = sel.iloc[0]
            matrix = [[r["tn"], r["fp"]], [r["fn"], r["tp"]]]
            fig = go.Figure(go.Heatmap(z=matrix, x=["Dự đoán: có mua lại", "Dự đoán: churn"],
                                       y=["Thực tế: có mua lại", "Thực tế: churn"],
                                       text=[[c.fmt_int(v) for v in row] for row in matrix],
                                       texttemplate="%{text}", colorscale="Blues", showscale=False))
            fig.update_layout(title="Ma trận nhầm lẫn của mô hình bàn giao (test)", height=320,
                              margin={"t": 50}, yaxis={"autorange": "reversed"})
            st.plotly_chart(fig, width="stretch")
        st.caption("Mô hình bàn giao được chọn theo Average Precision trên validation trước khi xem test. "
                   "Dummy (đoán tất cả là churn) có recall 100% nhưng không phân biệt được rủi ro.")
    if importance is not None:
        imp = importance.sort_values("mean_ap_drop")
        imp["Đặc trưng"] = imp["feature"].map(c.FEATURE_LABELS).fillna(imp["feature"])
        fig = px.bar(imp, x="mean_ap_drop", y="Đặc trưng", orientation="h", error_x="std_ap_drop")
        fig.update_layout(title="Độ quan trọng (giảm AP khi xáo trộn cột, test)", height=420,
                          margin={"t": 50}, xaxis_title="Mức giảm AP trung bình", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
        st.caption("Các biến tương quan có thể thay thế nhau nên mức giảm AP không phải nguyên nhân churn.")
