"""TV2: Leakage-safe RFM & behavioral feature engineering pipeline.

Run from the project root:
    python -m src.data.feature_engineering

Inputs (validated against TV1 Data Contract):
- data/processed/transactions.parquet
- data/processed/returns.parquet

Outputs (exact 14-column TV2 Data Contract):
- data/features/customer_snapshot.parquet  (all monthly snapshots incl. current unlabeled)
- data/features/train.parquet              (labeled temporal train split)
- data/features/val.parquet                (labeled temporal validation split)
- data/features/test.parquet               (labeled temporal test split)
- reports/feature_summary.json             (audited statistics, split info, SHA-256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.churn_labeling import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_LOOKBACK_DAYS,
    analyze_horizon_sensitivity,
    assign_churn_labels,
    generate_monthly_snapshots,
    temporal_train_val_test_split,
)
from src.data.preprocessing import PROJECT_ROOT, environment_versions, validate_processed_data

LOGGER = logging.getLogger(__name__)

DEFAULT_SHORT_WINDOW_DAYS = 30

KEY_COLUMNS = ["customer_id", "snapshot_date"]
FEATURE_COLUMNS = [
    "recency",
    "frequency",
    "monetary",
    "avg_order_value",
    "total_quantity",
    "unique_products",
    "customer_age",
    "avg_purchase_gap",
    "orders_last_30_days",
    "spending_last_30_days",
    "cancel_count",
]
TARGET_COLUMN = "churn"
CONTRACT_COLUMNS = KEY_COLUMNS + FEATURE_COLUMNS + [TARGET_COLUMN]

FLOAT_FEATURES = [
    "recency",
    "monetary",
    "avg_order_value",
    "customer_age",
    "avg_purchase_gap",
    "spending_last_30_days",
]
INT_FEATURES = [
    "frequency",
    "total_quantity",
    "unique_products",
    "orders_last_30_days",
    "cancel_count",
]


def _empty_feature_frame(include_target: bool = False) -> pd.DataFrame:
    """Create an empty DataFrame with exact TV2 contract dtypes."""
    data: dict[str, pd.Series] = {
        "customer_id": pd.Series(dtype="string"),
        "snapshot_date": pd.Series(dtype="datetime64[ns]"),
        "recency": pd.Series(dtype="float64"),
        "frequency": pd.Series(dtype="int64"),
        "monetary": pd.Series(dtype="float64"),
        "avg_order_value": pd.Series(dtype="float64"),
        "total_quantity": pd.Series(dtype="int64"),
        "unique_products": pd.Series(dtype="int64"),
        "customer_age": pd.Series(dtype="float64"),
        "avg_purchase_gap": pd.Series(dtype="float64"),
        "orders_last_30_days": pd.Series(dtype="int64"),
        "spending_last_30_days": pd.Series(dtype="float64"),
        "cancel_count": pd.Series(dtype="int64"),
    }
    if include_target:
        data[TARGET_COLUMN] = pd.Series(dtype="Int64")
    cols = CONTRACT_COLUMNS if include_target else (KEY_COLUMNS + FEATURE_COLUMNS)
    return pd.DataFrame(data)[cols]


def compute_snapshot_features(
    transactions: pd.DataFrame,
    returns: pd.DataFrame,
    snapshot_date: pd.Timestamp,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    short_window_days: int = DEFAULT_SHORT_WINDOW_DAYS,
) -> pd.DataFrame:
    """Compute the 11 RFM and behavioral features for customers active at snapshot T.

    Strict causality guarantee:
    - All inputs are filtered to ``invoice_date < T`` before any aggregation.
    - Only customers with >= 1 valid purchase in ``[T - lookback_days, T)`` are retained.
    - ``customer_age`` and ``avg_purchase_gap`` use all valid purchase history
      strictly before ``T`` (never ``>= T``).
    - ``cancel_count`` counts distinct ``C``/``c``-prefix invoices with non-null
      ``customer_id`` in ``returns`` within ``[T - lookback_days, T)``.
    """
    if lookback_days <= 0 or short_window_days <= 0:
        raise ValueError("lookback_days and short_window_days must be positive")
    if short_window_days > lookback_days:
        raise ValueError("short_window_days cannot exceed lookback_days")

    snap_ts = pd.Timestamp(snapshot_date)
    lookback_start = snap_ts - pd.Timedelta(days=lookback_days)
    short_start = snap_ts - pd.Timedelta(days=short_window_days)

    # Strict causality guard: drop anything at or after T immediately.
    tx_history = transactions.loc[transactions["invoice_date"] < snap_ts]
    if tx_history.empty:
        return _empty_feature_frame(include_target=False)

    tx_window = tx_history.loc[tx_history["invoice_date"] >= lookback_start]
    if tx_window.empty:
        return _empty_feature_frame(include_target=False)

    # Core 90-day observation window aggregations per customer.
    agg_90 = tx_window.groupby("customer_id", sort=True).agg(
        last_purchase=("invoice_date", "max"),
        frequency=("invoice_id", "nunique"),
        monetary=("total_amount", "sum"),
        total_quantity=("quantity", "sum"),
        unique_products=("product_id", "nunique"),
    )
    active_ids = agg_90.index

    # Recency (days from most recent purchase before T to T) & AOV.
    features = pd.DataFrame(index=active_ids)
    features["recency"] = (snap_ts - agg_90["last_purchase"]).dt.total_seconds() / 86400.0
    features["frequency"] = agg_90["frequency"].astype("int64")
    features["monetary"] = agg_90["monetary"].astype("float64")
    features["avg_order_value"] = (features["monetary"] / features["frequency"]).astype("float64")
    features["total_quantity"] = agg_90["total_quantity"].astype("int64")
    features["unique_products"] = agg_90["unique_products"].astype("int64")

    # Full observed history strictly < T for active customers: customer_age & avg_purchase_gap.
    tx_active_history = tx_history.loc[tx_history["customer_id"].isin(active_ids)]
    first_purchase = tx_active_history.groupby("customer_id", sort=False)["invoice_date"].min()
    features["customer_age"] = (
        (snap_ts - first_purchase.reindex(active_ids)).dt.total_seconds() / 86400.0
    ).astype("float64")

    # Order-level timestamps (min timestamp per unique invoice_id) strictly < T.
    # For k >= 2 sorted order timestamps t_1 <= ... <= t_k, mean consecutive gap
    # equals (t_k - t_1) / (k - 1). For k == 1, avg_purchase_gap is NaN (never 0).
    order_times = (
        tx_active_history.groupby(["customer_id", "invoice_id"], sort=False)["invoice_date"]
        .min()
        .reset_index()
    )
    order_span = order_times.groupby("customer_id", sort=False)["invoice_date"].agg(["count", "min", "max"])
    order_span = order_span.reindex(active_ids)
    multi_order = order_span["count"] >= 2
    span_days = (order_span["max"] - order_span["min"]).dt.total_seconds() / 86400.0
    denom = (order_span["count"] - 1).where(multi_order, np.nan)
    features["avg_purchase_gap"] = (span_days / denom).astype("float64")

    # Short-term 30-day window [T - 30d, T) activity.
    tx_short = tx_window.loc[tx_window["invoice_date"] >= short_start]
    if tx_short.empty:
        features["orders_last_30_days"] = np.int64(0)
        features["spending_last_30_days"] = np.float64(0.0)
    else:
        agg_30 = tx_short.groupby("customer_id", sort=False).agg(
            orders_last_30_days=("invoice_id", "nunique"),
            spending_last_30_days=("total_amount", "sum"),
        )
        features["orders_last_30_days"] = (
            agg_30["orders_last_30_days"].reindex(active_ids, fill_value=0).astype("int64")
        )
        features["spending_last_30_days"] = (
            agg_30["spending_last_30_days"].reindex(active_ids, fill_value=0.0).astype("float64")
        )

    # Cancel count from returns: distinct C/c-prefix invoices with non-null customer_id in [T - 90d, T).
    if returns.empty:
        features["cancel_count"] = np.int64(0)
    else:
        ret_mask = (
            (returns["invoice_date"] >= lookback_start)
            & (returns["invoice_date"] < snap_ts)
            & returns["customer_id"].notna()
            & returns["invoice_id"].str.upper().str.startswith("C", na=False)
        )
        ret_window = returns.loc[ret_mask]
        if ret_window.empty:
            features["cancel_count"] = np.int64(0)
        else:
            cancels = ret_window.groupby("customer_id", sort=False)["invoice_id"].nunique()
            features["cancel_count"] = cancels.reindex(active_ids, fill_value=0).astype("int64")

    result = features.reset_index()
    result["customer_id"] = result["customer_id"].astype("string")
    result.insert(1, "snapshot_date", pd.Series(snap_ts, index=result.index, dtype="datetime64[ns]"))
    result = result[KEY_COLUMNS + FEATURE_COLUMNS].sort_values(
        ["snapshot_date", "customer_id"], kind="stable"
    ).reset_index(drop=True)
    return result


def build_customer_snapshots(
    transactions: pd.DataFrame,
    returns: pd.DataFrame,
    snapshot_dates: Iterable[pd.Timestamp] | None = None,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    short_window_days: int = DEFAULT_SHORT_WINDOW_DAYS,
) -> pd.DataFrame:
    """Build the full monthly customer snapshot table with features and churn labels."""
    if transactions.empty:
        return _empty_feature_frame(include_target=True)

    min_ts = pd.Timestamp(transactions["invoice_date"].min())
    max_ts = pd.Timestamp(transactions["invoice_date"].max())
    if snapshot_dates is None:
        dates = generate_monthly_snapshots(min_ts, max_ts, lookback_days=lookback_days)
    else:
        dates = sorted({pd.Timestamp(d) for d in snapshot_dates})

    frames: list[pd.DataFrame] = []
    for snap_ts in dates:
        feat = compute_snapshot_features(
            transactions=transactions,
            returns=returns,
            snapshot_date=snap_ts,
            lookback_days=lookback_days,
            short_window_days=short_window_days,
        )
        if feat.empty:
            continue
        labels = assign_churn_labels(
            transactions=transactions,
            customer_ids=feat["customer_id"],
            snapshot_date=snap_ts,
            horizon_days=horizon_days,
            max_data_date=max_ts,
        )
        merged = feat.merge(labels, on=["customer_id", "snapshot_date"], how="left", validate="one_to_one")
        frames.append(merged[CONTRACT_COLUMNS])

    if not frames:
        return _empty_feature_frame(include_target=True)

    combined = pd.concat(frames, ignore_index=True)
    combined["customer_id"] = combined["customer_id"].astype("string")
    combined["snapshot_date"] = combined["snapshot_date"].astype("datetime64[ns]")
    for col in INT_FEATURES:
        combined[col] = combined[col].astype("int64")
    for col in FLOAT_FEATURES:
        combined[col] = combined[col].astype("float64")
    combined[TARGET_COLUMN] = combined[TARGET_COLUMN].astype("Int64")

    combined = combined[CONTRACT_COLUMNS].sort_values(
        ["snapshot_date", "customer_id"], kind="stable"
    ).reset_index(drop=True)
    validate_feature_frame(combined, lookback_days=lookback_days, require_labels=False)
    return combined


def validate_feature_frame(
    frame: pd.DataFrame,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    require_labels: bool = False,
) -> None:
    """Validate exact 14-column Data Contract, dtypes, key uniqueness, and invariants."""
    if list(frame.columns) != CONTRACT_COLUMNS:
        raise ValueError(
            f"Feature schema mismatch: expected {CONTRACT_COLUMNS}, got {list(frame.columns)}"
        )
    if not isinstance(frame["customer_id"].dtype, pd.StringDtype):
        raise ValueError(f"Expected string dtype for customer_id; got {frame['customer_id'].dtype}")
    if str(frame["snapshot_date"].dtype) != "datetime64[ns]":
        raise ValueError(f"Expected datetime64[ns] for snapshot_date; got {frame['snapshot_date'].dtype}")
    for col in INT_FEATURES:
        if str(frame[col].dtype) != "int64":
            raise ValueError(f"Expected int64 for {col}; got {frame[col].dtype}")
    for col in FLOAT_FEATURES:
        if str(frame[col].dtype) != "float64":
            raise ValueError(f"Expected float64 for {col}; got {frame[col].dtype}")
    if str(frame[TARGET_COLUMN].dtype) != "Int64":
        raise ValueError(f"Expected nullable Int64 for churn; got {frame[TARGET_COLUMN].dtype}")

    if frame["customer_id"].isna().any() or frame["snapshot_date"].isna().any():
        raise ValueError("Null values found in composite key (customer_id, snapshot_date)")
    if frame.duplicated(subset=KEY_COLUMNS).any():
        raise ValueError("Duplicate (customer_id, snapshot_date) keys detected")

    if frame.empty:
        return

    # Non-null & finite checks for all features except avg_purchase_gap (nullable for 1-order customers).
    required_non_null = [c for c in FEATURE_COLUMNS if c != "avg_purchase_gap"]
    for col in required_non_null:
        if frame[col].isna().any():
            raise ValueError(f"Unexpected null values in required feature '{col}'")
        if not np.isfinite(frame[col].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Non-finite values in feature '{col}'")

    non_null_gap = frame["avg_purchase_gap"].dropna()
    if not np.isfinite(non_null_gap.to_numpy(dtype=np.float64)).all():
        raise ValueError("Non-finite values in avg_purchase_gap")
    if (non_null_gap < 0).any():
        raise ValueError("Negative values found in avg_purchase_gap")

    # Domain invariants.
    if not ((frame["recency"] > 0) & (frame["recency"] <= float(lookback_days) + 1e-9)).all():
        raise ValueError(f"recency out of (0, {lookback_days}] range")
    if not (frame["frequency"] >= 1).all():
        raise ValueError("frequency must be >= 1 for active snapshot customers")
    if not (frame["monetary"] > 0).all():
        raise ValueError("monetary must be > 0")
    if not np.allclose(
        frame["avg_order_value"],
        frame["monetary"] / frame["frequency"],
        rtol=1e-12,
        atol=1e-8,
    ):
        raise ValueError("avg_order_value does not equal monetary / frequency")
    if not (frame["total_quantity"] >= 1).all():
        raise ValueError("total_quantity must be >= 1")
    if not (frame["unique_products"] >= 1).all():
        raise ValueError("unique_products must be >= 1")
    if not (frame["customer_age"] + 1e-9 >= frame["recency"]).all():
        raise ValueError("customer_age must be >= recency")
    if not ((frame["orders_last_30_days"] >= 0) & (frame["orders_last_30_days"] <= frame["frequency"])).all():
        raise ValueError("orders_last_30_days must be in [0, frequency]")
    if not (
        (frame["spending_last_30_days"] >= 0)
        & (frame["spending_last_30_days"] <= frame["monetary"] + 1e-6)
    ).all():
        raise ValueError("spending_last_30_days must be in [0, monetary]")
    if not (frame["cancel_count"] >= 0).all():
        raise ValueError("cancel_count must be >= 0")

    if require_labels and frame[TARGET_COLUMN].isna().any():
        raise ValueError("Missing churn labels where labels are required")
    non_null_churn = frame[TARGET_COLUMN].dropna()
    if not non_null_churn.isin([0, 1]).all():
        raise ValueError("churn values must be strictly 0 or 1")


def content_sha256(frame: pd.DataFrame) -> str:
    """Deterministic SHA-256 hash of a DataFrame's contents (index-independent)."""
    hashed = pd.util.hash_pandas_object(frame.reset_index(drop=True), index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def export_feature_parquet(
    frame: pd.DataFrame,
    path: Path,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    require_labels: bool = False,
) -> dict[str, Any]:
    """Write Snappy Parquet without index and verify exact round-trip equality."""
    validate_feature_frame(frame, lookback_days=lookback_days, require_labels=require_labels)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", compression="snappy", index=False)

    restored = pd.read_parquet(path, engine="pyarrow")
    validate_feature_frame(restored, lookback_days=lookback_days, require_labels=require_labels)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), restored, check_exact=True)

    schema = pq.read_schema(path)
    cid_type = schema.field("customer_id").type
    if not (pa.types.is_string(cid_type) or pa.types.is_large_string(cid_type)):
        raise ValueError(f"Arrow string schema not preserved for customer_id: {cid_type}")

    try:
        display_path = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        display_path = str(path)

    return {
        "path": display_path,
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "bytes": int(path.stat().st_size),
        "content_sha256": content_sha256(frame),
    }


def summarize_features(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute descriptive statistics and missing rates for all 11 features."""
    stats: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        series = frame[col].astype("float64")
        non_null = series.dropna()
        stats[col] = {
            "dtype": str(frame[col].dtype),
            "non_null_count": int(non_null.shape[0]),
            "missing_count": int(series.isna().sum()),
            "missing_rate": float(series.isna().mean()),
            "mean": float(non_null.mean()) if len(non_null) else None,
            "std": float(non_null.std()) if len(non_null) > 1 else None,
            "min": float(non_null.min()) if len(non_null) else None,
            "p25": float(non_null.quantile(0.25)) if len(non_null) else None,
            "median": float(non_null.median()) if len(non_null) else None,
            "p75": float(non_null.quantile(0.75)) if len(non_null) else None,
            "p95": float(non_null.quantile(0.95)) if len(non_null) else None,
            "max": float(non_null.max()) if len(non_null) else None,
        }
    return stats


def run_feature_pipeline(
    transactions_path: Path = PROJECT_ROOT / "data/processed/transactions.parquet",
    returns_path: Path = PROJECT_ROOT / "data/processed/returns.parquet",
    output_dir: Path = PROJECT_ROOT / "data/features",
    report_path: Path | None = PROJECT_ROOT / "reports/feature_summary.json",
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    short_window_days: int = DEFAULT_SHORT_WINDOW_DAYS,
    train_end: str | pd.Timestamp | None = None,
    val_end: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Run the full end-to-end TV2 feature engineering and temporal split pipeline."""
    transactions_path = Path(transactions_path)
    returns_path = Path(returns_path)
    output_dir = Path(output_dir)

    LOGGER.info("Loading TV1 processed datasets from %s and %s", transactions_path, returns_path)
    transactions = pd.read_parquet(transactions_path, engine="pyarrow")
    returns = pd.read_parquet(returns_path, engine="pyarrow")
    validate_processed_data(transactions, returns=False)
    validate_processed_data(returns, returns=True)

    snapshots = build_customer_snapshots(
        transactions=transactions,
        returns=returns,
        lookback_days=lookback_days,
        horizon_days=horizon_days,
        short_window_days=short_window_days,
    )
    train_df, val_df, test_df, split_meta = temporal_train_val_test_split(
        snapshots=snapshots,
        horizon_days=horizon_days,
        train_end=train_end,
        val_end=val_end,
    )

    artifacts = {
        "customer_snapshot": export_feature_parquet(
            snapshots, output_dir / "customer_snapshot.parquet", lookback_days=lookback_days, require_labels=False
        ),
        "train": export_feature_parquet(
            train_df, output_dir / "train.parquet", lookback_days=lookback_days, require_labels=True
        ),
        "val": export_feature_parquet(
            val_df, output_dir / "val.parquet", lookback_days=lookback_days, require_labels=True
        ),
        "test": export_feature_parquet(
            test_df, output_dir / "test.parquet", lookback_days=lookback_days, require_labels=True
        ),
    }

    # Per-snapshot summary table and horizon sensitivity analysis (30d / 60d / 90d).
    snapshot_dates = sorted(pd.Timestamp(d) for d in snapshots["snapshot_date"].unique())
    horizon_df = analyze_horizon_sensitivity(
        transactions=transactions,
        snapshot_dates=snapshot_dates,
        lookback_days=lookback_days,
        horizons=(30, 60, 90),
    )
    monthly_summary = []
    for _, row in horizon_df.iterrows():
        snap_ts = pd.Timestamp(row["snapshot_date"])
        sub = snapshots.loc[snapshots["snapshot_date"] == snap_ts]
        if sub["churn"].isna().all():
            split_label = "unlabeled_current"
        elif snap_ts <= pd.Timestamp(split_meta["train_end"]):
            split_label = "train"
        elif snap_ts <= pd.Timestamp(split_meta["val_end"]):
            split_label = "val"
        else:
            split_label = "test"
        monthly_summary.append({
            "snapshot_date": snap_ts.date().isoformat(),
            "split": split_label,
            "active_customers": int(row["active_customers"]),
            "churn_rate_30d": None if pd.isna(row["churn_rate_30d"]) else round(float(row["churn_rate_30d"]), 6),
            "churn_rate_60d": None if pd.isna(row["churn_rate_60d"]) else round(float(row["churn_rate_60d"]), 6),
            "churn_rate_90d": None if pd.isna(row["churn_rate_90d"]) else round(float(row["churn_rate_90d"]), 6),
        })

    # Feature correlations with churn on train split (no leakage from val/test).
    train_churn_float = train_df["churn"].astype("float64")
    train_correlations = {
        col: round(float(train_df[col].astype("float64").corr(train_churn_float)), 6)
        for col in FEATURE_COLUMNS
    }

    summary: dict[str, Any] = {
        "config": {
            "lookback_days": lookback_days,
            "horizon_days": horizon_days,
            "short_window_days": short_window_days,
            "contract_columns": CONTRACT_COLUMNS,
        },
        "environment": environment_versions(),
        "input_data": {
            "transactions_rows": int(len(transactions)),
            "transactions_min_date": pd.Timestamp(transactions["invoice_date"].min()).isoformat(),
            "transactions_max_date": pd.Timestamp(transactions["invoice_date"].max()).isoformat(),
            "returns_rows": int(len(returns)),
        },
        "total_snapshots": len(snapshot_dates),
        "labeled_snapshots": int(len(snapshot_dates) - len(split_meta["unlabeled_snapshot_dates"])),
        "total_snapshot_rows": int(len(snapshots)),
        "total_unique_customers_in_snapshots": int(snapshots["customer_id"].nunique()),
        "split_metadata": split_meta,
        "artifacts": artifacts,
        "feature_stats_all_snapshots": summarize_features(snapshots),
        "feature_stats_train": summarize_features(train_df),
        "train_feature_churn_pearson_corr": train_correlations,
        "monthly_summary": monthly_summary,
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        LOGGER.info("Wrote feature summary report to %s", report_path)

    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TV2 Feature Engineering & Temporal Churn Split Pipeline")
    parser.add_argument(
        "--transactions",
        type=Path,
        default=PROJECT_ROOT / "data/processed/transactions.parquet",
        help="Path to clean transactions Parquet from TV1",
    )
    parser.add_argument(
        "--returns",
        type=Path,
        default=PROJECT_ROOT / "data/processed/returns.parquet",
        help="Path to returns Parquet from TV1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/features",
        help="Directory to write train/val/test/customer_snapshot Parquets",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports/feature_summary.json",
        help="Path to write JSON summary report",
    )
    parser.add_argument("--lookback-days", type=int, default=DEFAULT_LOOKBACK_DAYS)
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--short-window-days", type=int, default=DEFAULT_SHORT_WINDOW_DAYS)
    parser.add_argument("--train-end", type=str, default=None, help="Override train cutoff YYYY-MM-DD")
    parser.add_argument("--val-end", type=str, default=None, help="Override val cutoff YYYY-MM-DD")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    summary = run_feature_pipeline(
        transactions_path=args.transactions,
        returns_path=args.returns,
        output_dir=args.output_dir,
        report_path=args.report,
        lookback_days=args.lookback_days,
        horizon_days=args.horizon_days,
        short_window_days=args.short_window_days,
        train_end=args.train_end,
        val_end=args.val_end,
    )
    splits = summary["split_metadata"]["splits"]
    print(
        f"TV2 pipeline complete: customer_snapshot={summary['total_snapshot_rows']:,} rows "
        f"({summary['total_snapshots']} snapshots) | "
        f"train={splits['train']['rows']:,} (churn={splits['train']['churn_rate']:.2%}) | "
        f"val={splits['val']['rows']:,} (churn={splits['val']['churn_rate']:.2%}) | "
        f"test={splits['test']['rows']:,} (churn={splits['test']['churn_rate']:.2%})"
    )


if __name__ == "__main__":
    main()
