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
