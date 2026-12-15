"""Trang 3 - Behavior Mining: luật kết hợp FP-Growth (TV3)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app import common as c


def render() -> None:
    st.title("Khai phá hành vi mua cùng nhau")
    st.caption("FP-Growth trên giỏ hàng theo hóa đơn (support ≥ 1%, confidence ≥ 30%, lift > 1, tối đa 3 sản "
               "phẩm). Lift > 1 chỉ cho thấy mua cùng nhiều hơn mức độc lập, **không chứng minh nhân quả**.")
    try:
        rules = c.load_rules()
    except c.ArtifactError as exc:
        st.error(f"Không thể hiển thị trang này: {exc}")
        st.stop()

    tab_rules, tab_recommend, tab_stability = st.tabs(
        ["Bảng luật", "Gợi ý bán kèm theo giỏ hàng", "Độ ổn định & ví dụ ứng dụng"])
    with tab_rules:
        _rules_tab(rules)
    with tab_recommend:
        _recommend_tab(rules)
    with tab_stability:
        _stability_tab()


def _rules_tab(rules: pd.DataFrame) -> None:
    cols = st.columns(4)
    min_support = cols[0].slider("Support tối thiểu", 0.01, float(rules["support"].max()),
                                 0.01, 0.001, format="%.3f")
    min_conf = cols[1].slider("Confidence tối thiểu", 0.3, 1.0, 0.3, 0.05)
    min_lift = cols[2].slider("Lift tối thiểu", 1.0, float(rules["lift"].max()), 1.0, 1.0)
    sort_by = cols[3].selectbox("Sắp xếp theo", ["lift", "confidence", "support"])
    query = st.text_input("Tìm theo tên sản phẩm", placeholder="ví dụ: POPPY'S, MUG, TROWEL")

    view = rules.loc[(rules["support"] >= min_support) & (rules["confidence"] >= min_conf)
                     & (rules["lift"] >= min_lift)]
    if query:
        mask = (view["antecedent_text"].str.contains(query, case=False, regex=False)
                | view["consequent_text"].str.contains(query, case=False, regex=False))
        view = view.loc[mask]
    view = view.sort_values(sort_by, ascending=False)
    st.markdown(f"**{c.fmt_int(len(view))}** / {c.fmt_int(len(rules))} luật thỏa bộ lọc.")
    if view.empty:
        st.info("Không có luật nào thỏa bộ lọc. Hãy nới ngưỡng.")
        return
    st.dataframe(
        view[["antecedent_text", "consequent_text", "support", "confidence", "lift", "basket_count"]]
        .rename(columns={"antecedent_text": "Nếu mua", "consequent_text": "Thì thường mua kèm",
                         "support": "Support", "confidence": "Confidence", "lift": "Lift",
                         "basket_count": "Số giỏ"}),
        hide_index=True, width="stretch",
        column_config={"Support": st.column_config.NumberColumn(format="%.4f"),
                       "Confidence": st.column_config.NumberColumn(format="%.3f"),
                       "Lift": st.column_config.NumberColumn(format="%.1f")})
    fig = px.scatter(view, x="support", y="confidence", color="lift", size="basket_count",
                     hover_data=["antecedent_text", "consequent_text"], color_continuous_scale="Viridis")
    fig.update_layout(title="Support - Confidence - Lift", height=380, margin={"t": 50})
    st.plotly_chart(fig, width="stretch")
    st.caption("Các luật đảo chiều có thể đến từ cùng một tập sản phẩm nên không phải phát hiện độc lập.")


def _recommend_tab(rules: pd.DataFrame) -> None:
    names = c.product_names(rules)
    options = sorted(set(names.values()))
    basket = st.multiselect("Sản phẩm trong giỏ", options, placeholder="Chọn một hoặc nhiều sản phẩm")
    if not basket:
        st.info("Chọn sản phẩm để xem gợi ý. Luật chỉ áp dụng khi giỏ chứa đủ các sản phẩm ở vế trái.")
        return
    chosen = set(basket)
    applies = rules.loc[rules["antecedent_names"].map(lambda ant: set(ant) <= chosen)]
    applies = applies.loc[applies["consequent_names"].map(lambda con: not set(con) <= chosen)]
    if applies.empty:
        st.warning("Không có luật nào áp dụng cho giỏ này.")
        return
    out = applies.sort_values(["confidence", "lift"], ascending=False)
    st.dataframe(out[["antecedent_text", "consequent_text", "confidence", "lift", "support"]].rename(
        columns={"antecedent_text": "Vì giỏ có", "consequent_text": "Gợi ý thêm", "confidence": "Confidence",
                 "lift": "Lift", "support": "Support"}), hide_index=True, width="stretch")
    st.caption("Kiểm tra tồn kho trước khi hiển thị gợi ý; hiệu quả chưa được kiểm chứng bằng A/B test.")


def _stability_tab() -> None:
    temporal = c.optional("rules_temporal", "Chưa hiển thị được đánh giá theo thời gian.")
    if temporal is not None:
        kept = temporal["retains_thresholds"].astype(str).str.lower().eq("true")
        st.metric("Luật giữ được ngưỡng ở giai đoạn sau", c.fmt_pct(kept.mean()),
                  help="Luật học trước 01/06/2011, chỉ số tính lại sau mốc này (gồm cả luật không còn xuất hiện).")
        fig = px.scatter(temporal, x="confidence_early", y="confidence_later",
                         color=kept.map({True: "Giữ ngưỡng", False: "Không giữ"}),
                         labels={"confidence_early": "Confidence giai đoạn đầu",
                                 "confidence_later": "Confidence giai đoạn sau", "color": ""})
        fig.update_layout(title="Confidence giai đoạn đầu so với giai đoạn sau", height=360, margin={"t": 50})
        st.plotly_chart(fig, width="stretch")
    sens = c.optional("sensitivity")
    if sens is not None:
        st.subheader("Độ nhạy theo ngưỡng")
        st.dataframe(sens.rename(columns={"min_support": "Support tối thiểu", "min_confidence": "Confidence tối thiểu",
                                          "frequent_itemsets": "Itemset phổ biến", "rules": "Số luật"}),
                     hide_index=True, width="stretch")
    examples = c.optional("rule_examples")
    if examples is not None:
        st.subheader("Ví dụ ứng dụng")
        for _, row in examples.iterrows():
            ant = " + ".join(c._json_list(row["antecedent_names"]))
            con = " + ".join(c._json_list(row["consequent_names"]))
            with st.expander(f"{ant} → {con}"):
                st.markdown(f"**Hành động:** {row['action']}  \n**Chỉ tiêu đánh giá:** {row['evaluation_kpi']}")
