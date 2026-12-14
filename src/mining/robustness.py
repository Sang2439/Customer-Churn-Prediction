"""Train-only clustering stability and forward-time rule evaluation.

python -m src.mining.robustness
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from src.data.preprocessing import PROJECT_ROOT, validate_processed_data
from src.mining.clustering import RFM_COLUMNS, fit_rfm_clustering
from src.mining.association_rules import build_baskets, mine_rules, serialize_items


def evaluate_rules(rules: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Recount fixed rules on all invoices, including zero/unknown antecedents.

    Undefined confidence (no A) or lift (no A/no B) remains NaN, never infinity.
    """
    denominator = transactions.invoice_id.nunique()
    if denominator == 0:
        raise ValueError("Evaluation requires at least one purchase invoice")
    invoices = {str(product): set(group.invoice_id)
                for product, group in transactions.groupby("product_id")}
    def count(items):
        groups = [invoices.get(str(item), set()) for item in items]
        return len(set.intersection(*groups)) if groups else denominator
    rows = []
    for rule in rules.itertuples():
        left = set(json.loads(rule.antecedents))
        right = set(json.loads(rule.consequents))
        if not left or not right or left & right:
            raise ValueError("Rule sides must be nonempty and disjoint")
        a, b, ab = count(left), count(right), count(left | right)
        rows.append({"antecedents": rule.antecedents, "consequents": rule.consequents,
                     "baskets": denominator, "antecedent_count": a,
                     "consequent_count": b, "basket_count": ab,
                     "support": ab / denominator,
                     "confidence": ab / a if a else np.nan,
                     "lift": ab * denominator / (a * b) if a and b else np.nan})
    return pd.DataFrame(rows, columns=["antecedents", "consequents", "baskets",
                                       "antecedent_count", "consequent_count", "basket_count",
                                       "support", "confidence", "lift"])


def split_invoices(transactions: pd.DataFrame, cutoff: pd.Timestamp):
    """No basket may be split into two time periods."""
    dates = transactions.groupby("invoice_id").invoice_date.agg(["min", "max"])
    if ((dates["min"] < cutoff) & (dates["max"] >= cutoff)).any():
        raise ValueError("An invoice crosses the time cutoff")
    before = transactions.loc[transactions.invoice_date.lt(cutoff)].copy()
    after = transactions.loc[transactions.invoice_date.ge(cutoff)].copy()
    if before.empty or after.empty:
        raise ValueError("Both time periods must contain purchase invoices")
    return before, after


def run_robustness(root: Path = PROJECT_ROOT, seeds=(7, 21, 42, 84, 123),
                   sample_size: int = 2000) -> dict:
    root = Path(root)
    output = root / "outputs"
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_parquet(root / "data/features/train.parquet")
    baseline = joblib.load(root / "models/clustering_pipeline.joblib")
    baseline_bytes = (root / "models/clustering_pipeline.joblib").read_bytes()
    with threadpool_limits(limits=1):
        baseline_labels = baseline.predict(train[RFM_COLUMNS])
    records, runs = [], []
    for seed in seeds:
        print(f"Stability: seed={seed}", flush=True)
        pipeline, _, scores = fit_rfm_clustering(train, sample_size, random_state=seed)
        k = pipeline.named_steps["kmeans"].n_clusters
        with threadpool_limits(limits=1):
            ari = adjusted_rand_score(baseline_labels, pipeline.predict(train[RFM_COLUMNS]))
        scores["seed"] = seed
        records.extend(scores.to_dict("records"))
        runs.append({"seed": seed, "selected_k": k, "ari_vs_saved_model": ari,
                     "selected_silhouette": float(scores.loc[scores.k.eq(k), "silhouette"].iloc[0])})
    pd.DataFrame(records).to_csv(output / "cluster_stability_scores.csv", index=False)
    runs_frame = pd.DataFrame(runs)
    runs_frame.to_csv(output / "cluster_stability_runs.csv", index=False)
    aggregate = pd.DataFrame(records).groupby("k").agg(
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        silhouette_min=("silhouette", "min"), silhouette_max=("silhouette", "max"),
    ).reset_index()
    aggregate.to_csv(output / "cluster_stability_summary.csv", index=False)

    transactions = pd.read_parquet(root / "data/processed/transactions.parquet")
    validate_processed_data(transactions)
    cutoff = pd.Timestamp("2011-06-01")
    before, after = split_invoices(transactions, cutoff)
    print("Temporal rules: mine before 2011-06-01; evaluate fixed rules afterward", flush=True)
    baskets = build_baskets(before)
    itemsets, mined = mine_rules(baskets)
    fixed = mined[["antecedents", "consequents"]].copy()
    for col in fixed:
        fixed[col] = fixed[col].map(serialize_items)
    fixed = fixed.sort_values(["antecedents", "consequents"]).reset_index(drop=True)
    early = evaluate_rules(fixed, before)
    later = evaluate_rules(fixed, after)
    keys = ["antecedents", "consequents"]
    temporal = early.merge(later, on=keys, suffixes=("_early", "_later"), validate="one_to_one")
    temporal["retains_thresholds"] = (temporal.support_later.ge(.01)
                                       & temporal.confidence_later.ge(.30)
                                       & temporal.lift_later.gt(1))
    temporal["confidence_change"] = temporal.confidence_later - temporal.confidence_early
    temporal["support_change"] = temporal.support_later - temporal.support_early
    temporal.to_csv(output / "association_rules_temporal.csv", index=False)
    # Sensitivity uses early-period data only; never tune thresholds on later results.
    sensitivity = []
    for support in (.005, .01, .02):
        frequent, candidate = mine_rules(baskets, min_support=support)
        for confidence in (.30, .50):
            filtered = candidate.loc[candidate.confidence.ge(confidence)]
            sensitivity.append({"min_support": support, "min_confidence": confidence,
                                "frequent_itemsets": len(frequent), "rules": len(filtered)})
    pd.DataFrame(sensitivity).to_csv(output / "association_threshold_sensitivity.csv", index=False)
    # Select 5 distinct item unions by early-period metrics, without looking ahead.
    examples = temporal.sort_values(
        ["lift_early", "confidence_early", "support_early", "antecedents", "consequents"],
        ascending=[False, False, False, True, True],
    ).copy()
    examples["union"] = examples.apply(
        lambda row: serialize_items(set(json.loads(row.antecedents)) | set(json.loads(row.consequents))), axis=1
    )
    examples = examples.drop_duplicates("union").head(5).drop(columns="union")
    names = (before.dropna(subset=["product_name"])
             .groupby(["product_id", "product_name"]).size().rename("rows").reset_index()
             .sort_values(["product_id", "rows", "product_name"], ascending=[True, False, True])
             .drop_duplicates("product_id").set_index("product_id").product_name.to_dict())
    for side in keys:
        examples[side[:-1] + "_names"] = examples[side].map(
            lambda value: json.dumps([names.get(p, p) for p in json.loads(value)], ensure_ascii=False)
        )
    examples["action"] = "Gợi ý sản phẩm vế phải khi giỏ chứa đủ mã ở vế trái; kiểm tra tồn kho trước khi hiển thị."
    examples["evaluation_kpi"] = "Tỷ lệ thêm sản phẩm gợi ý vào giỏ; tỷ lệ mua kèm; lợi nhuận tăng thêm trong A/B test."
    examples.to_csv(output / "rule_application_examples.csv", index=False)
    profiles = pd.read_csv(output / "cluster_profiles.csv")
    actions = profiles.loc[profiles.split.eq("train"), ["cluster", "recency_median", "frequency_median", "monetary_median"]].copy()
    median_r = train.recency.median()
    actions["action"] = actions.recency_median.map(
        lambda recency: "Nhắc mua lại theo chu kỳ; khảo sát lý do gián đoạn; giới hạn ưu đãi."
        if recency >= median_r else "Chăm sóc sau mua; gợi ý sản phẩm bổ sung phù hợp giỏ hàng."
    )
    actions["evaluation_kpi"] = "Tỷ lệ mua lại trong 30 ngày; lợi nhuận sau chi phí ưu đãi; tỷ lệ từ chối nhận tin."
    actions["evidence_limit"] = "Đề xuất từ hồ sơ train; hiệu quả can thiệp chưa được kiểm chứng."
    actions.to_csv(output / "segment_actions.csv", index=False)
    if (root / "models/clustering_pipeline.joblib").read_bytes() != baseline_bytes:
        raise AssertionError("Stability analysis must not overwrite the saved model")
    summary = {
        "seeds": list(seeds), "sample_size": min(sample_size, len(train)),
        "scope": "joint perturbation of initialization and silhouette sample on train only; not bootstrap stability",
        "selected_k_counts": {str(k): int(v) for k, v in runs_frame.selected_k.value_counts().items()},
        "ari_min": float(runs_frame.ari_vs_saved_model.min()),
        "ari_mean": float(runs_frame.ari_vs_saved_model.mean()),
        "cutoff": str(cutoff), "early_baskets": int(before.invoice_id.nunique()),
        "later_baskets": int(after.invoice_id.nunique()),
        "early_end": str(before.invoice_date.max()), "later_start": str(after.invoice_date.min()),
        "later_end": str(after.invoice_date.max()),
        "early_rule_count": len(fixed), "rules_retaining_thresholds": int(temporal.retains_thresholds.sum()),
        "zero_later_union": int(temporal.basket_count_later.eq(0).sum()),
        "undefined_later_confidence": int(temporal.confidence_later.isna().sum()),
        "baseline_model_unchanged": True, "example_selection": "top early lift, confidence, support; unique product unions; no later filtering",
    }
    (root / "reports/robustness_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_robustness(), indent=2))
