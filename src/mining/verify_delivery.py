"""Verify mining results against source snapshots and invoice counts.

Run after tests and executed notebooks: python -m src.mining.verify_delivery
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.data.preprocessing import PROJECT_ROOT
from src.mining.clustering import RFM_COLUMNS, profile_segments


def verify_delivery(root: Path = PROJECT_ROOT) -> dict:
    root = Path(root)
    snapshot = pd.read_parquet(root / "data/features/customer_snapshot.parquet")
    train = pd.read_parquet(root / "data/features/train.parquet")
    segments = pd.read_csv(root / "outputs/customer_segments.csv", dtype={"customer_id": "string", "churn": "Int64"},
                           parse_dates=["snapshot_date"])
    profiles = pd.read_csv(root / "outputs/cluster_profiles.csv")
    keys = ["customer_id", "snapshot_date"]
    if len(snapshot) != len(segments) or segments.duplicated(keys).any():
        raise AssertionError("Snapshot output row/key mismatch")
    pd.testing.assert_frame_equal(
        snapshot.sort_values(keys).reset_index(drop=True),
        segments[list(snapshot.columns)].sort_values(keys).reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10,
    )
    pipeline = joblib.load(root / "models/clustering_pipeline.joblib")
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_,
                               np.log1p(train[RFM_COLUMNS]).mean().to_numpy(), rtol=1e-12)
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(pipeline.predict(segments[RFM_COLUMNS]), segments.cluster)
    pca = joblib.load(root / "models/clustering_pca.joblib")
    np.testing.assert_allclose(pca.transform(pipeline[:-1].transform(segments[RFM_COLUMNS])),
                               segments[["pca_1", "pca_2"]], atol=1e-10)
    expected_profiles = profile_segments(segments)
    expected_profiles["churn_rate"] = expected_profiles.churn_rate.astype(float)
    pd.testing.assert_frame_equal(expected_profiles, profiles, check_dtype=False,
                                   check_exact=False, rtol=1e-10, atol=1e-10)
    scores = pd.read_csv(root / "outputs/cluster_scores.csv")
    if scores.k.tolist() != list(range(2, 9)):
        raise AssertionError("Incomplete k sweep")
    best_k = int(scores.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
    if pipeline.named_steps["kmeans"].n_clusters != best_k:
        raise AssertionError("Saved model does not match selected k")

    transactions = pd.read_parquet(root / "data/processed/transactions.parquet")
    # Independent counting from raw invoice IDs, not from the FP-Growth matrix.
    invoices = {product: set(group.invoice_id) for product, group in transactions.groupby("product_id")}
    denominator = transactions.invoice_id.nunique()
    summary = json.loads((root / "reports/association_summary.json").read_text(encoding="utf-8"))
    if denominator != summary["baskets"]:
        raise AssertionError("Support denominator mismatch")
    rules = pd.read_csv(root / "outputs/association_rules.csv")
    def count(items):
        return len(set.intersection(*(invoices[item] for item in items)))
    for row in rules.itertuples():
        left, right = set(json.loads(row.antecedents)), set(json.loads(row.consequents))
        if not left or not right or left & right or len(left | right) > summary["max_len"]:
            raise AssertionError("Invalid antecedent/consequent")
        union_count, left_count, right_count = count(left | right), count(left), count(right)
        expected = [union_count / denominator, union_count / left_count,
                    union_count * denominator / (left_count * right_count)]
        np.testing.assert_allclose([row.support, row.confidence, row.lift], expected, rtol=1e-10)
        if row.basket_count != union_count:
            raise AssertionError("Incorrect rule basket count")
        if (row.support + 1e-12 < summary["min_support"]
            or row.confidence + 1e-12 < summary["min_confidence"]
            or row.lift <= summary["lift_strictly_greater_than"]):
            raise AssertionError("Exported rule fails configured thresholds")
    itemsets = pd.read_csv(root / "outputs/frequent_itemsets.csv")
    for row in itemsets.itertuples():
        items = json.loads(row.itemsets)
        if len(items) != row.length or len(items) > summary["max_len"]:
            raise AssertionError("Invalid itemset length")
        np.testing.assert_allclose(row.support, count(items) / denominator, rtol=1e-10)

    # Recount both periods, including disappeared rules and missing denominators.
    from src.mining.robustness import evaluate_rules, split_invoices
    temporal = pd.read_csv(root / "outputs/association_rules_temporal.csv")
    before, after = split_invoices(transactions, pd.Timestamp("2011-06-01"))
    sides = ["antecedents", "consequents"]
    for suffix, period in (("early", before), ("later", after)):
        recounted = evaluate_rules(temporal[sides], period)
        for col in recounted.columns.difference(sides):
            np.testing.assert_allclose(recounted[col], temporal[f"{col}_{suffix}"], rtol=1e-10, atol=1e-12, equal_nan=True)
    retained = temporal.support_later.ge(.01) & temporal.confidence_later.ge(.30) & temporal.lift_later.gt(1)
    np.testing.assert_array_equal(retained, temporal.retains_thresholds)
    stability = pd.read_csv(root / "outputs/cluster_stability_scores.csv")
    runs = pd.read_csv(root / "outputs/cluster_stability_runs.csv")
    assert len(runs) == 5 and runs.seed.nunique() == 5
    for row in runs.itertuples():
        sweep = stability.loc[stability.seed.eq(row.seed)]
        assert sorted(sweep.k) == list(range(2, 9))
        assert row.selected_k == int(sweep.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0].k)
    examples = pd.read_csv(root / "outputs/rule_application_examples.csv")
    assert 3 <= len(examples) <= 5
    unions = [frozenset(json.loads(row.antecedents) + json.loads(row.consequents)) for row in examples.itertuples()]
    assert len(set(unions)) == len(examples)

    notebook_checks = {}
    for filename in ("03_clustering.ipynb", "04_association_rules.ipynb"):
        notebook = nbformat.read(root / "notebooks" / filename, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        errors = [output for cell in cells for output in cell.outputs if output.output_type == "error"]
        if not cells or errors or any(cell.execution_count is None for cell in cells):
            raise AssertionError(f"Notebook not fully executed: {filename}")
        notebook_checks[filename] = {"code_cells": len(cells), "errors": len(errors),
                                    "image_outputs": sum("image/png" in out.get("data", {})
                                                         for cell in cells for out in cell.outputs)}
    suites = ET.parse(root / "reports/test_results_tv3.xml").getroot()
    cases = suites.findall(".//testcase")
    failures = sum(case.find(tag) is not None for case in cases for tag in ("failure", "error", "skipped"))
    if failures or not cases:
        raise AssertionError("Feature engineering/mining tests failed, skipped, or missing")
    result = {"passed": True, "unit_tests": len(cases), "unit_test_failures_errors_skips": failures,
              "snapshot_rows": len(segments), "source_values_preserved": True,
              "unique_keys": True, "scaler_matches_train_only": True,
              "saved_model_predictions_match": True, "pca_coordinates_match": True,
              "profiles_reconciled": True, "k_sweep_and_selection": True,
              "rules_independently_recounted": len(rules),
              "itemsets_independently_recounted": len(itemsets), "notebooks": notebook_checks,
              "temporal_rules_recounted": len(temporal), "stability_runs_verified": len(runs),
              "distinct_application_examples": len(examples)}
    (root / "reports/delivery_validation_tv3.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    print(json.dumps(verify_delivery(), indent=2))
