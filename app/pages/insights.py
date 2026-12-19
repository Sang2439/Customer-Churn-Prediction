"""Phần Insights & hành động của trang Prediction/Insights."""

from __future__ import annotations

import streamlit as st

from app import common as c


def render_insights(seg) -> None:
    st.subheader("Hành động đề xuất theo phân khúc")
    actions = c.optional("segment_actions", "Chưa hiển thị được hành động theo cụm.")
    profiles = c.optional("profiles")
    if actions is not None:
        for _, row in actions.iterrows():
            title = c.cluster_name(row["cluster"])
            extra = ""
            if profiles is not None:
                test = profiles.loc[profiles["split"].eq("test") & profiles["cluster"].eq(row["cluster"])]
                if not test.empty:
                    extra = f" · churn thực tế trên test {c.fmt_pct(test.iloc[0]['churn_rate'])}"
            with st.expander(f"{title}{extra}", expanded=True):
                st.markdown(f"**Hành động:** {row['action']}  \n**Chỉ tiêu đánh giá:** {row['evaluation_kpi']}")
                st.caption(f"Giới hạn bằng chứng: {row['evidence_limit']}")

    importance = c.optional("importance")
    if importance is not None:
        top = importance.sort_values("mean_ap_drop", ascending=False).head(3)
        names = ", ".join(c.FEATURE_LABELS.get(f, f).split(" (")[0].lower() for f in top["feature"])
        st.subheader("Tín hiệu mô hình dùng nhiều nhất")
        st.markdown(f"Ba biến làm giảm AP nhiều nhất khi bị xáo trộn: **{names}**. "
                    "Có thể theo dõi các chỉ số này để cảnh báo sớm, nhưng chưa kết luận được nguyên nhân.")


def render_replay() -> None:
    """Read the offline run, without training in Streamlit."""
    import pandas as pd

    base = c.PROJECT_ROOT / "outputs"
    figures = c.PROJECT_ROOT / "reports/figures"
    summary = base / "replay_summary.csv"
    monthly = base / "replay_monthly.csv"
    plots = {key: figures / f"replay_{key}.png"
             for key in ("bar", "beeswarm", "metrics", "shap_time")}
    if not all(path.exists() for path in (summary, monthly, *plots.values())):
        st.info("Chưa có đủ kết quả thực nghiệm học liên tục.")
        return

    st.subheader("So sánh ba chiến lược XGBoost")
    st.caption("Static giữ nguyên mô hình. Incremental thêm cây khi nhãn đã đủ 30 ngày. "
               "Replay học thêm cả mẫu lịch sử. Các chỉ số gộp chỉ tính trên dự đoán đã có nhãn.")
    columns = ["strategy", "n", "f1", "precision", "recall", "roc_auc", "average_precision"]
    st.dataframe(pd.read_csv(summary)[columns].round(5), hide_index=True, width="stretch")
    st.image(str(plots["metrics"]), width="stretch")
    with st.expander("Điểm theo từng tháng"):
        st.dataframe(pd.read_csv(monthly)[["snapshot_date", *columns]].round(5), hide_index=True)
    st.subheader("Yếu tố ảnh hưởng đến dự đoán của mô hình Static")
    st.caption("Trên tập kiểm thử, độ dài thanh cho biết mức đóng góp tuyệt đối trung bình. "
               "Mỗi chấm là một lượt khách. Đỏ biểu thị giá trị cao, xanh biểu thị giá trị thấp. "
               "Điểm bên phải số 0 làm tăng log-odds churn.")
    left, right = st.columns(2)
    left.image(str(plots["bar"]), width="stretch")
    right.image(str(plots["beeswarm"]), width="stretch")
    st.subheader("Mức ảnh hưởng của từng đặc trưng theo tháng")
    st.image(str(plots["shap_time"]), width="stretch")
    st.caption("SHAP được tính tại lúc dự đoán, kể cả khi chưa có nhãn. "
               "Mức ảnh hưởng có thể thay đổi theo nhóm khách và theo mô hình. "
               "Riêng biến động này chưa đủ để kết luận có concept drift.")
