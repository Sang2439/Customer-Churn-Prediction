"""Regression checks for temporal isolation and basket statistics."""
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.mining.clustering import RFM_COLUMNS, fit_rfm_clustering, profile_segments
from src.mining.association_rules import basket_sizes, build_baskets, mine_rules, serialize_items


def test_invoice_baskets_deduplicate_items_and_keep_singletons():
    transactions = pd.DataFrame({
        "invoice_id": ["1", "1", "1", "2", "3", "4"],
        "product_id": ["A", "A", "B", "A", "B", "C"],
    })
    baskets = build_baskets(transactions)
    assert baskets.shape == (4, 3)
    assert all(isinstance(dtype, pd.SparseDtype) for dtype in baskets.dtypes)
    assert baskets.sparse.to_coo().nnz == 5
    assert baskets.loc["1", "A"] and baskets.loc["1", "B"]
    assert basket_sizes(baskets).tolist() == [2, 1, 1, 1]


def test_rule_support_confidence_lift_have_known_denominators():
    # A: 3/4, B: 2/4, A&B: 2/4. A->B confidence=2/3, lift=4/3.
    pairs = [("1", "A"), ("1", "B"), ("2", "A"), ("2", "B"),
             ("3", "A"), ("4", "C")]
    baskets = build_baskets(pd.DataFrame(pairs, columns=["invoice_id", "product_id"]))
    _, rules = mine_rules(baskets, min_support=.25, min_confidence=.3)
    rule = rules.loc[rules.antecedents.eq(frozenset(["A"]))
                     & rules.consequents.eq(frozenset(["B"]))].iloc[0]
    assert rule["support"] == pytest.approx(.5)
    assert rule["confidence"] == pytest.approx(2 / 3)
    assert rule["lift"] == pytest.approx(4 / 3)
    assert all(len(a | b) <= 3 and not (a & b)
               for a, b in zip(rules.antecedents, rules.consequents))


def test_no_frequent_pairs_returns_empty_rules_without_crashing():
    baskets = build_baskets(pd.DataFrame({"invoice_id": ["1", "2"], "product_id": ["A", "B"]}))
    itemsets, rules = mine_rules(baskets, min_support=.5)
    assert len(itemsets) == 2 and rules.empty
    assert json.loads(serialize_items(frozenset(["B", "A"]))) == ["A", "B"]


def test_thresholds_and_maximum_itemset_length():
    pairs = [(str(i), p) for i in range(5) for p in "ABC"] + [("5", "D")]
    baskets = build_baskets(pd.DataFrame(pairs, columns=["invoice_id", "product_id"]))
    itemsets, rules = mine_rules(baskets, .1, .3, 1., max_len=2)
    assert itemsets.itemsets.map(len).max() == 2
    assert rules.support.ge(.1).all() and rules.confidence.ge(.3).all() and rules.lift.gt(1).all()
    with pytest.raises(ValueError):
        mine_rules(baskets, min_support=0)


def test_clustering_uses_rfm_only_and_predict_does_not_refit():
    rng = np.random.default_rng(42)
    rfm = np.vstack([rng.uniform([1, 5, 3000], [10, 12, 9000], (35, 3)),
                     rng.uniform([60, 1, 20], [90, 2, 100], (35, 3))])
    train = pd.DataFrame(rfm, columns=RFM_COLUMNS).assign(churn=0, customer_id="unused")
    pipeline, pca, scores = fit_rfm_clustering(train)
    expected_scaler = StandardScaler().fit(np.log1p(train[RFM_COLUMNS]))
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, expected_scaler.mean_)
    assert scores.k.tolist() == list(range(2, 9))
    assert pipeline.named_steps["kmeans"].n_clusters == int(scores.loc[scores.silhouette.idxmax(), "k"])
    centers = pipeline.named_steps["kmeans"].cluster_centers_.copy()
    scaler_mean = pipeline.named_steps["scaler"].mean_.copy()
    future = train[RFM_COLUMNS] * 100
    with threadpool_limits(limits=1):
        pipeline.predict(future)
    np.testing.assert_array_equal(pipeline.named_steps["scaler"].mean_, scaler_mean)
    np.testing.assert_array_equal(pipeline.named_steps["kmeans"].cluster_centers_, centers)
    changed = train.assign(churn=1, customer_id="different")
    other, other_pca, other_scores = fit_rfm_clustering(changed)
    np.testing.assert_allclose(other.named_steps["kmeans"].cluster_centers_, centers)
    np.testing.assert_allclose(other_pca.components_, pca.components_)
    pd.testing.assert_frame_equal(scores, other_scores)


def test_profiles_preserve_original_units_and_unknown_churn():
    data = pd.DataFrame({"split": ["train", "train", "unlabeled_current"],
                         "cluster": [0, 0, 0], "customer_id": ["a", "a", "a"],
                         "recency": [10., 20., 30.], "frequency": [1, 3, 2],
                         "monetary": [100., 300., 200.],
                         "churn": pd.array([0, 1, None], dtype="Int64")})
    profiles = profile_segments(data).set_index("split")
    assert profiles.loc["train", "monetary_median"] == 200
    assert profiles.loc["train", "unique_customers"] == 1
    assert profiles.loc["train", "snapshot_rows"] == 2
    assert profiles.loc["train", "churn_rate"] == .5
    assert pd.isna(profiles.loc["unlabeled_current", "churn_rate"])


def test_temporal_rules_include_missing_products_and_correct_denominators():
    from src.mining.robustness import evaluate_rules
    rules = pd.DataFrame({"antecedents": ['["A"]', '["X"]', '["A"]'],
                          "consequents": ['["B"]', '["B"]', '["X"]']})
    later = pd.DataFrame({"invoice_id": ["1", "1", "2", "3"],
                          "product_id": ["A", "B", "A", "C"]})
    result = evaluate_rules(rules, later)
    assert result.loc[0, "support"] == pytest.approx(1 / 3)
    assert result.loc[0, "confidence"] == .5
    assert result.loc[0, "lift"] == 1.5
    assert result.loc[1, "support"] == 0
    assert pd.isna(result.loc[1, "confidence"])
    assert pd.isna(result.loc[1, "lift"])
    assert result.loc[2, "confidence"] == 0
    assert pd.isna(result.loc[2, "lift"])


def test_invoice_temporal_cutoff_does_not_split_baskets():
    from src.mining.robustness import split_invoices
    tx = pd.DataFrame({"invoice_id": ["1", "2"],
                       "invoice_date": pd.to_datetime(["2011-05-31", "2011-06-01"])})
    early, later = split_invoices(tx, pd.Timestamp("2011-06-01"))
    assert early.invoice_id.tolist() == ["1"]
    assert later.invoice_id.tolist() == ["2"]
    crossing = pd.DataFrame({"invoice_id": ["1", "1"], "invoice_date": tx.invoice_date})
    with pytest.raises(ValueError, match="crosses"):
        split_invoices(crossing, pd.Timestamp("2011-06-01"))
