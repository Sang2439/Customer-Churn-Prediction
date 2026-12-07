"""Unit tests for TV2 feature engineering, churn labeling, temporal splits, and leakage guards.

All tests run on small deterministic synthetic fixtures (plus fast read-only
contract checks on generated artifacts when present) and never mutate real data.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.churn_labeling import (
    analyze_horizon_sensitivity,
    assign_churn_labels,
    generate_monthly_snapshots,
    has_complete_label_window,
    temporal_train_val_test_split,
    validate_temporal_split,
)
from src.data.feature_engineering import (
    CONTRACT_COLUMNS,
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    build_customer_snapshots,
    compute_snapshot_features,
    content_sha256,
    export_feature_parquet,
    run_feature_pipeline,
    validate_feature_frame,
)
from src.models import churn_labeling as models_churn_labeling


def make_tx(rows: list[dict]) -> pd.DataFrame:
    """Build a valid TV1-contract transactions DataFrame from concise row dicts."""
    defaults = {
        "invoice_id": "500001",
        "product_id": "P001",
        "product_name": "Item",
        "quantity": 1,
        "invoice_date": pd.Timestamp("2010-01-15 10:00:00"),
        "unit_price": 10.0,
        "customer_id": "10001",
        "country": "United Kingdom",
    }
    records = []
    for row in rows:
        rec = {**defaults, **row}
        rec["invoice_date"] = pd.Timestamp(rec["invoice_date"])
        rec["total_amount"] = float(rec["quantity"]) * float(rec["unit_price"])
        records.append(rec)
    df = pd.DataFrame(records)
    for col in ("invoice_id", "product_id", "product_name", "customer_id", "country"):
        df[col] = df[col].astype("string")
    df["quantity"] = df["quantity"].astype("int64")
    df["unit_price"] = df["unit_price"].astype("float64")
    df["total_amount"] = df["total_amount"].astype("float64")
    df["invoice_date"] = df["invoice_date"].astype("datetime64[ns]")
    return df[
        [
            "invoice_id",
            "product_id",
            "product_name",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
            "total_amount",
        ]
    ]


def empty_returns() -> pd.DataFrame:
    return make_tx([]).iloc[0:0] if False else pd.DataFrame({
        "invoice_id": pd.Series(dtype="string"),
        "product_id": pd.Series(dtype="string"),
        "product_name": pd.Series(dtype="string"),
        "quantity": pd.Series(dtype="int64"),
        "invoice_date": pd.Series(dtype="datetime64[ns]"),
        "unit_price": pd.Series(dtype="float64"),
        "customer_id": pd.Series(dtype="string"),
        "country": pd.Series(dtype="string"),
        "total_amount": pd.Series(dtype="float64"),
    })


def test_models_churn_labeling_reexports_canonical_symbols():
    assert models_churn_labeling.assign_churn_labels is assign_churn_labels
    assert models_churn_labeling.temporal_train_val_test_split is temporal_train_val_test_split
    assert models_churn_labeling.validate_temporal_split is validate_temporal_split


def test_monthly_snapshot_generation_boundaries():
    snaps = generate_monthly_snapshots(
        min_date=pd.Timestamp("2009-12-01 07:45:00"),
        max_date=pd.Timestamp("2011-12-09 12:50:00"),
        lookback_days=90,
    )
    assert snaps[0] == pd.Timestamp("2010-03-01")
    assert snaps[-1] == pd.Timestamp("2011-12-01")
    assert len(snaps) == 22

    # When min_date starts mid-month, first snapshot rolls up to next 1st of month.
    snaps_mid = generate_monthly_snapshots(
        min_date=pd.Timestamp("2010-01-15 09:00:00"),
        max_date=pd.Timestamp("2010-06-20 12:00:00"),
        lookback_days=90,
    )
    assert snaps_mid == [pd.Timestamp("2010-05-01"), pd.Timestamp("2010-06-01")]


def test_exact_feature_calculations_on_synthetic_fixture():
    """Hand-verify every single one of the 11 features on known values."""
    T = pd.Timestamp("2010-06-01 00:00:00")
    tx = make_tx([
        # Customer A: 1 order BEFORE 90-day lookback (for customer_age & avg_purchase_gap)
        {"customer_id": "A", "invoice_id": "100", "product_id": "P1", "quantity": 1, "unit_price": 50.0, "invoice_date": "2010-01-01 00:00:00"},
        # Customer A: 2 line items on SAME invoice in [T-90, T-30) -> frequency += 1 (NOT 2!)
        {"customer_id": "A", "invoice_id": "101", "product_id": "P1", "quantity": 2, "unit_price": 10.0, "invoice_date": "2010-04-02 00:00:00"},
        {"customer_id": "A", "invoice_id": "101", "product_id": "P2", "quantity": 3, "unit_price": 20.0, "invoice_date": "2010-04-02 00:01:00"},
        # Customer A: 1 invoice in [T-30, T) -> 10 days before T
        {"customer_id": "A", "invoice_id": "102", "product_id": "P3", "quantity": 4, "unit_price": 25.0, "invoice_date": "2010-05-22 00:00:00"},
        # Customer B: single invoice ever (in [T-90, T-30)) -> avg_purchase_gap MUST be NaN
        {"customer_id": "B", "invoice_id": "201", "product_id": "P9", "quantity": 5, "unit_price": 12.0, "invoice_date": "2010-04-12 00:00:00"},
        # Customer C: only purchased BEFORE [T-90, T) -> MUST NOT appear in snapshot T
        {"customer_id": "C", "invoice_id": "301", "product_id": "P1", "quantity": 1, "unit_price": 10.0, "invoice_date": "2010-02-01 00:00:00"},
    ])
    ret = make_tx([
        # Customer A: 2 lines on same C-invoice in [T-90, T) -> counts as 1 cancel!
        {"customer_id": "A", "invoice_id": "C900", "product_id": "P1", "quantity": -1, "unit_price": 10.0, "invoice_date": "2010-04-10 00:00:00"},
        {"customer_id": "A", "invoice_id": "C900", "product_id": "P2", "quantity": -1, "unit_price": 20.0, "invoice_date": "2010-04-10 00:00:00"},
        # Customer A: lowercase c-prefix invoice in [T-90, T) -> counts as 2nd cancel!
        {"customer_id": "A", "invoice_id": "c901", "product_id": "P3", "quantity": -2, "unit_price": 25.0, "invoice_date": "2010-05-25 00:00:00"},
        # Customer A: non-C negative return -> MUST NOT count as cancel_count
        {"customer_id": "A", "invoice_id": "9999", "product_id": "P1", "quantity": -5, "unit_price": 0.0, "invoice_date": "2010-05-01 00:00:00"},
        # Customer A: C-invoice BEFORE [T-90, T) -> MUST NOT count in 90-day cancel_count
        {"customer_id": "A", "invoice_id": "C800", "product_id": "P1", "quantity": -1, "unit_price": 10.0, "invoice_date": "2010-01-15 00:00:00"},
        # Missing customer_id return -> MUST be ignored safely
        {"customer_id": None, "invoice_id": "C902", "product_id": "P1", "quantity": -1, "unit_price": 10.0, "invoice_date": "2010-05-15 00:00:00"},
    ])

    feat = compute_snapshot_features(tx, ret, snapshot_date=T, lookback_days=90, short_window_days=30)
    assert list(feat.columns) == KEY_COLUMNS + FEATURE_COLUMNS
    assert feat["customer_id"].tolist() == ["A", "B"]

    row_a = feat.loc[feat["customer_id"] == "A"].iloc[0]
    assert row_a["recency"] == pytest.approx(10.0)
    assert row_a["frequency"] == 2
    assert row_a["monetary"] == pytest.approx(20.0 + 60.0 + 100.0)
    assert row_a["avg_order_value"] == pytest.approx(180.0 / 2.0)
    assert row_a["total_quantity"] == 2 + 3 + 4
    assert row_a["unique_products"] == 3
    assert row_a["customer_age"] == pytest.approx((T - pd.Timestamp("2010-01-01")).days)
    # 3 distinct invoices < T: 2010-01-01, 2010-04-02, 2010-05-22 -> span = 141 days / 2 gaps = 70.5 days
    assert row_a["avg_purchase_gap"] == pytest.approx((pd.Timestamp("2010-05-22") - pd.Timestamp("2010-01-01")).days / 2.0)
    assert row_a["orders_last_30_days"] == 1
    assert row_a["spending_last_30_days"] == pytest.approx(100.0)
    assert row_a["cancel_count"] == 2

    row_b = feat.loc[feat["customer_id"] == "B"].iloc[0]
    assert row_b["recency"] == pytest.approx(50.0)
    assert row_b["frequency"] == 1
    assert row_b["monetary"] == pytest.approx(60.0)
    assert pd.isna(row_b["avg_purchase_gap"])
    assert row_b["orders_last_30_days"] == 0
    assert row_b["spending_last_30_days"] == pytest.approx(0.0)
    assert row_b["cancel_count"] == 0


def test_zero_future_leakage_under_perturbation():
    """Adding, modifying, or deleting any transactions/returns at >= T must NEVER change features at T."""
    T = pd.Timestamp("2010-06-01 00:00:00")
    base_tx = make_tx([
        {"customer_id": "A", "invoice_id": "101", "product_id": "P1", "quantity": 2, "unit_price": 15.0, "invoice_date": "2010-05-10 12:00:00"},
        {"customer_id": "B", "invoice_id": "201", "product_id": "P2", "quantity": 1, "unit_price": 40.0, "invoice_date": "2010-04-15 09:00:00"},
    ])
    base_ret = make_tx([
        {"customer_id": "A", "invoice_id": "C101", "product_id": "P1", "quantity": -1, "unit_price": 15.0, "invoice_date": "2010-05-12 09:00:00"},
    ])

    future_tx = pd.concat([
        base_tx,
        make_tx([
            # Exact boundary T and after T
            {"customer_id": "A", "invoice_id": "901", "product_id": "P9", "quantity": 999, "unit_price": 500.0, "invoice_date": "2010-06-01 00:00:00"},
            {"customer_id": "B", "invoice_id": "902", "product_id": "P8", "quantity": 50, "unit_price": 100.0, "invoice_date": "2010-06-15 10:00:00"},
            {"customer_id": "NEW", "invoice_id": "903", "product_id": "P7", "quantity": 10, "unit_price": 10.0, "invoice_date": "2010-06-01 00:00:01"},
        ]),
    ], ignore_index=True)
    future_ret = pd.concat([
        base_ret,
        make_tx([
            {"customer_id": "A", "invoice_id": "C999", "product_id": "P9", "quantity": -10, "unit_price": 10.0, "invoice_date": "2010-06-01 00:00:00"},
            {"customer_id": "B", "invoice_id": "C998", "product_id": "P8", "quantity": -5, "unit_price": 10.0, "invoice_date": "2010-06-05 12:00:00"},
        ]),
    ], ignore_index=True)

    f_base = compute_snapshot_features(base_tx, base_ret, snapshot_date=T)
    f_perturbed = compute_snapshot_features(future_tx, future_ret, snapshot_date=T)
    pd.testing.assert_frame_equal(f_base, f_perturbed, check_exact=True)


def test_exact_half_open_window_boundaries():
    """Verify exact [T-90, T) observation and [T, T+30) label half-open boundaries."""
    T = pd.Timestamp("2010-06-01 00:00:00")
    t_minus_90 = T - pd.Timedelta(days=90)
    t_plus_30 = T + pd.Timedelta(days=30)

    tx = make_tx([
        # Customer IN_LEFT: exactly at T - 90d -> INCLUDED in lookback
        {"customer_id": "IN_LEFT", "invoice_id": "1", "invoice_date": t_minus_90},
        # Customer OUT_LEFT: 1 second before T - 90d -> EXCLUDED from lookback
        {"customer_id": "OUT_LEFT", "invoice_id": "2", "invoice_date": t_minus_90 - pd.Timedelta(seconds=1)},
        # Customer AT_T_ONLY: purchase strictly at T -> NOT active in [T-90, T)
        {"customer_id": "AT_T_ONLY", "invoice_id": "3", "invoice_date": T},
        # Customer RET_AT_T: active in lookback + buys at exact T -> churn = 0
        {"customer_id": "RET_AT_T", "invoice_id": "4", "invoice_date": T - pd.Timedelta(days=5)},
        {"customer_id": "RET_AT_T", "invoice_id": "5", "invoice_date": T},
        # Customer CHURN_AT_END: active in lookback + next purchase at exact T + 30d -> outside [T, T+30) -> churn = 1
        {"customer_id": "CHURN_AT_END", "invoice_id": "6", "invoice_date": T - pd.Timedelta(days=5)},
        {"customer_id": "CHURN_AT_END", "invoice_id": "7", "invoice_date": t_plus_30},
        # Customer RET_BEFORE_END: active + next purchase 1s before T + 30d -> churn = 0
        {"customer_id": "RET_BEFORE_END", "invoice_id": "8", "invoice_date": T - pd.Timedelta(days=5)},
        {"customer_id": "RET_BEFORE_END", "invoice_id": "9", "invoice_date": t_plus_30 - pd.Timedelta(seconds=1)},
        # Anchor transaction after T + 30d so max_data_date >= T + 30d
        {"customer_id": "ANCHOR", "invoice_id": "10", "invoice_date": t_plus_30 + pd.Timedelta(days=5)},
    ])

    snap = build_customer_snapshots(tx, empty_returns(), snapshot_dates=[T], lookback_days=90, horizon_days=30)
    by_cust = snap.set_index("customer_id")
    assert set(by_cust.index) == {"IN_LEFT", "RET_AT_T", "CHURN_AT_END", "RET_BEFORE_END"}
    assert "OUT_LEFT" not in by_cust.index
    assert "AT_T_ONLY" not in by_cust.index
    assert by_cust.loc["IN_LEFT", "recency"] == pytest.approx(90.0)
    assert by_cust.loc["IN_LEFT", "churn"] == 1
    assert by_cust.loc["RET_AT_T", "churn"] == 0
    assert by_cust.loc["CHURN_AT_END", "churn"] == 1
    assert by_cust.loc["RET_BEFORE_END", "churn"] == 0


def test_return_in_future_window_does_not_prevent_churn():
    """A cancellation/return in [T, T+30) is NOT a purchase -> churn must remain 1."""
    T = pd.Timestamp("2010-06-01 00:00:00")
    tx = make_tx([
        {"customer_id": "A", "invoice_id": "1", "invoice_date": "2010-05-15 10:00:00"},
        {"customer_id": "OTHER", "invoice_id": "2", "invoice_date": "2010-07-05 10:00:00"},
    ])
    ret = make_tx([
        {"customer_id": "A", "invoice_id": "C1", "quantity": -1, "invoice_date": "2010-06-10 10:00:00"},
    ])
    snap = build_customer_snapshots(tx, ret, snapshot_dates=[T])
    assert snap.loc[snap["customer_id"] == "A", "churn"].iloc[0] == 1


def test_incomplete_future_window_produces_nullable_churn_and_excluded_from_splits():
    """Snapshots without full 30 days of future data get churn=pd.NA and stay out of train/val/test."""
    # 5 monthly snapshots: Apr, May, Jun, Jul (labeled), Aug (unlabeled since max_date is Aug 15)
    dates = [
        ("2010-01-10", "1"), ("2010-02-10", "2"), ("2010-03-10", "3"),
        ("2010-04-10", "4"), ("2010-05-10", "5"), ("2010-06-10", "6"),
        ("2010-07-10", "7"), ("2010-08-15", "8"),
    ]
    tx = make_tx([
        {"customer_id": "A", "invoice_id": inv, "invoice_date": f"{dt} 10:00:00"}
        for dt, inv in dates
    ])
    assert has_complete_label_window(pd.Timestamp("2010-07-01"), pd.Timestamp("2010-08-15"), 30)
    assert not has_complete_label_window(pd.Timestamp("2010-08-01"), pd.Timestamp("2010-08-15"), 30)

    snaps = build_customer_snapshots(tx, empty_returns())
    aug = snaps.loc[snaps["snapshot_date"] == pd.Timestamp("2010-08-01")]
    assert len(aug) == 1
    assert pd.isna(aug["churn"].iloc[0])

    train_df, val_df, test_df, meta = temporal_train_val_test_split(
        snaps, horizon_days=30, train_end="2010-05-01", val_end="2010-06-01"
    )
    assert meta["unlabeled_rows"] == 1
    for split in (train_df, val_df, test_df):
        assert split["churn"].notna().all()
        assert pd.Timestamp("2010-08-01") not in set(split["snapshot_date"])


def test_temporal_split_rejects_label_window_overlap():
    """Splitting across February (28 days) with 30-day horizon MUST raise ValueError."""
    rows = []
    for snap in ("2011-01-01", "2011-02-01", "2011-03-01", "2011-04-01"):
        rows.append({
            "customer_id": "10001",
            "snapshot_date": pd.Timestamp(snap),
            "recency": 10.0,
            "frequency": 1,
            "monetary": 50.0,
            "avg_order_value": 50.0,
            "total_quantity": 2,
            "unique_products": 1,
            "customer_age": 10.0,
            "avg_purchase_gap": np.nan,
            "orders_last_30_days": 1,
            "spending_last_30_days": 50.0,
            "cancel_count": 0,
            "churn": 1,
        })
    df = pd.DataFrame(rows)
    df["customer_id"] = df["customer_id"].astype("string")
    df["churn"] = df["churn"].astype("Int64")

    # 2011-02-01 + 30 days = 2011-03-03 > 2011-03-01 -> MUST FAIL!
    with pytest.raises(ValueError, match="Label-window leakage"):
        temporal_train_val_test_split(df, horizon_days=30, train_end="2011-02-01", val_end="2011-03-01")


def test_contract_validation_catches_violations():
    base = pd.DataFrame([{
        "customer_id": "10001",
        "snapshot_date": pd.Timestamp("2010-06-01"),
        "recency": 5.0,
        "frequency": 2,
        "monetary": 100.0,
        "avg_order_value": 50.0,
        "total_quantity": 4,
        "unique_products": 2,
        "customer_age": 30.0,
        "avg_purchase_gap": 25.0,
        "orders_last_30_days": 1,
        "spending_last_30_days": 60.0,
        "cancel_count": 0,
        "churn": 0,
    }])
    base["customer_id"] = base["customer_id"].astype("string")
    base["snapshot_date"] = base["snapshot_date"].astype("datetime64[ns]")
    base["churn"] = base["churn"].astype("Int64")
    validate_feature_frame(base, require_labels=True)

    # Duplicate composite key
    dup = pd.concat([base, base], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_feature_frame(dup)

    # Wrong AOV
    bad_aov = base.copy()
    bad_aov["avg_order_value"] = 999.0
    with pytest.raises(ValueError, match="avg_order_value"):
        validate_feature_frame(bad_aov)

    # orders_last_30_days > frequency
    bad_30 = base.copy()
    bad_30["orders_last_30_days"] = 5
    with pytest.raises(ValueError, match="orders_last_30_days"):
        validate_feature_frame(bad_30)

    # spending_last_30_days > monetary
    bad_spend = base.copy()
    bad_spend["spending_last_30_days"] = 150.0
    with pytest.raises(ValueError, match="spending_last_30_days"):
        validate_feature_frame(bad_spend)

    # customer_age < recency
    bad_age = base.copy()
    bad_age["customer_age"] = 2.0
    with pytest.raises(ValueError, match="customer_age"):
        validate_feature_frame(bad_age)

    # negative avg_purchase_gap
    bad_gap = base.copy()
    bad_gap["avg_purchase_gap"] = -1.0
    with pytest.raises(ValueError, match="avg_purchase_gap"):
        validate_feature_frame(bad_gap)

    # recency > lookback
    bad_rec = base.copy()
    bad_rec["recency"] = 95.0
    with pytest.raises(ValueError, match="recency"):
        validate_feature_frame(bad_rec)

    # missing churn when require_labels=True
    na_churn = base.copy()
    na_churn["churn"] = pd.Series([pd.NA], dtype="Int64")
    validate_feature_frame(na_churn, require_labels=False)
    with pytest.raises(ValueError, match="Missing churn labels"):
        validate_feature_frame(na_churn, require_labels=True)


def test_short_30_day_window_exact_boundary():
    """Verify exact [T-30, T) half-open boundary for orders_last_30_days & spending_last_30_days."""
    T = pd.Timestamp("2010-06-01 00:00:00")
    t_minus_30 = T - pd.Timedelta(days=30)
    tx = make_tx([
        # Exactly at T - 30d -> INCLUDED in last 30 days
        {"customer_id": "A", "invoice_id": "1", "quantity": 1, "unit_price": 25.0, "invoice_date": t_minus_30},
        # 1 second before T - 30d -> EXCLUDED from last 30 days (still in 90-day lookback)
        {"customer_id": "A", "invoice_id": "2", "quantity": 1, "unit_price": 75.0, "invoice_date": t_minus_30 - pd.Timedelta(seconds=1)},
    ])
    feat = compute_snapshot_features(tx, empty_returns(), snapshot_date=T)
    row = feat.iloc[0]
    assert row["frequency"] == 2
    assert row["monetary"] == pytest.approx(100.0)
    assert row["orders_last_30_days"] == 1
    assert row["spending_last_30_days"] == pytest.approx(25.0)


def test_parquet_round_trip_and_pipeline_reproducibility(tmp_path: Path):
    """End-to-end pipeline on a synthetic dataset is deterministic and Parquet round-trip exact."""
    tx_rows = []
    for month_idx in range(1, 10):
        dt = pd.Timestamp(f"2010-{month_idx:02d}-10 10:00:00")
        tx_rows.append({"customer_id": "1001", "invoice_id": f"50{month_idx}1", "product_id": "P1", "quantity": 2, "unit_price": 15.0, "invoice_date": dt})
        if month_idx % 2 == 1:
            tx_rows.append({"customer_id": "1002", "invoice_id": f"50{month_idx}2", "product_id": "P2", "quantity": 3, "unit_price": 20.0, "invoice_date": dt})
    tx = make_tx(tx_rows)
    ret = make_tx([
        {"customer_id": "1001", "invoice_id": "C5051", "product_id": "P1", "quantity": -1, "unit_price": 15.0, "invoice_date": "2010-05-12 10:00:00"},
    ])
    tx_path = tmp_path / "transactions.parquet"
    ret_path = tmp_path / "returns.parquet"
    tx.to_parquet(tx_path, index=False)
    ret.to_parquet(ret_path, index=False)

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    s1 = run_feature_pipeline(tx_path, ret_path, output_dir=out1, report_path=tmp_path / "r1.json")
    s2 = run_feature_pipeline(tx_path, ret_path, output_dir=out2, report_path=tmp_path / "r2.json")

    for name in ("customer_snapshot", "train", "val", "test"):
        assert s1["artifacts"][name]["content_sha256"] == s2["artifacts"][name]["content_sha256"]
        df1 = pd.read_parquet(out1 / f"{name}.parquet")
        df2 = pd.read_parquet(out2 / f"{name}.parquet")
        pd.testing.assert_frame_equal(df1, df2, check_exact=True)


def test_horizon_sensitivity_returns_expected_columns():
    tx = make_tx([
        {"customer_id": "1001", "invoice_id": "1", "invoice_date": "2010-01-10 10:00:00"},
        {"customer_id": "1001", "invoice_id": "2", "invoice_date": "2010-04-15 10:00:00"},
        {"customer_id": "1001", "invoice_id": "3", "invoice_date": "2010-06-20 10:00:00"},
        {"customer_id": "1001", "invoice_id": "4", "invoice_date": "2010-08-20 10:00:00"},
    ])
    sens = analyze_horizon_sensitivity(tx, [pd.Timestamp("2010-05-01")], horizons=(30, 60, 90))
    assert list(sens.columns) == ["snapshot_date", "active_customers", "churn_rate_30d", "churn_rate_60d", "churn_rate_90d"]
    assert sens["churn_rate_30d"].iloc[0] == 1.0  # next purchase is 50 days later
    assert sens["churn_rate_60d"].iloc[0] == 0.0  # bought within 60 days


def test_real_generated_artifacts_satisfy_contract_and_split_invariants():
    """Verify the actual data/features/*.parquet files produced for handover."""
    features_dir = Path("data/features")
    if not (features_dir / "customer_snapshot.parquet").is_file():
        pytest.skip("Generated feature parquets not present")

    snap = pd.read_parquet(features_dir / "customer_snapshot.parquet")
    train_df = pd.read_parquet(features_dir / "train.parquet")
    val_df = pd.read_parquet(features_dir / "val.parquet")
    test_df = pd.read_parquet(features_dir / "test.parquet")

    validate_feature_frame(snap, require_labels=False)
    validate_feature_frame(train_df, require_labels=True)
    validate_feature_frame(val_df, require_labels=True)
    validate_feature_frame(test_df, require_labels=True)
    validate_temporal_split(train_df, val_df, test_df, horizon_days=30)

    # Exact reconciliation: labeled rows in customer_snapshot == train + val + test
    labeled_snap = snap.loc[snap["churn"].notna()].reset_index(drop=True)
    recombined = pd.concat([train_df, val_df, test_df], ignore_index=True).sort_values(
        ["snapshot_date", "customer_id"], kind="stable"
    ).reset_index(drop=True)
    pd.testing.assert_frame_equal(labeled_snap, recombined, check_exact=True)
    assert snap["churn"].isna().sum() > 0  # current unlabeled snapshot preserved for TV3/TV5
    assert content_sha256(labeled_snap) == content_sha256(recombined)
