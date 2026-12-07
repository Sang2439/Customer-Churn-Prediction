"""TV2: Snapshot scheduling, future-window churn labeling, and temporal splitting.

Canonical module for churn target definition and leakage-safe train/val/test
splits on UCI Online Retail II processed transactions.

Key conventions (Data Contract):
- Observation window: [T - 90 days, T) — features only.
- Prediction / label window: [T, T + 30 days) — labels only.
- churn = 0 if a customer has >= 1 valid purchase in [T, T + 30 days).
- churn = 1 if a customer has no valid purchase in [T, T + 30 days).
- churn = pd.NA if T + 30 days > max_data_date (incomplete future window).
- Temporal split guarantees zero label-window overlap between adjacent splits:
  max(train.snapshot_date) + horizon <= min(val.snapshot_date) and
  max(val.snapshot_date) + horizon <= min(test.snapshot_date).
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd

DEFAULT_LOOKBACK_DAYS = 90
DEFAULT_HORIZON_DAYS = 30
DEFAULT_TRAIN_END = pd.Timestamp("2011-05-01")
DEFAULT_VAL_END = pd.Timestamp("2011-08-01")


def generate_monthly_snapshots(
    min_date: pd.Timestamp,
    max_date: pd.Timestamp,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> list[pd.Timestamp]:
    """Return 1st-of-month snapshot timestamps T with >= lookback_days of calendar history.

    The first snapshot is the earliest month-start timestamp T such that
    ``(T - min_date.normalize()).days >= lookback_days``. The last snapshot is
    the latest month-start timestamp ``<= max_date.normalize()``.
    """
    if lookback_days <= 0:
        raise ValueError(f"lookback_days must be positive; got {lookback_days}")
    min_ts = pd.Timestamp(min_date)
    max_ts = pd.Timestamp(max_date)
    if min_ts > max_ts:
        raise ValueError(f"min_date ({min_ts}) cannot exceed max_date ({max_ts})")

    earliest_valid = min_ts.normalize() + pd.Timedelta(days=lookback_days)
    # Snap up to the first of the month >= earliest_valid
    if earliest_valid.day == 1:
        first_snapshot = earliest_valid
    else:
        first_snapshot = (earliest_valid + pd.offsets.MonthBegin(1)).normalize()

    last_snapshot = max_ts.normalize().replace(day=1)
    if first_snapshot > last_snapshot:
        return []
    return list(pd.date_range(first_snapshot, last_snapshot, freq="MS"))


def has_complete_label_window(
    snapshot_date: pd.Timestamp,
    max_data_date: pd.Timestamp,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> bool:
    """Return True iff the full [T, T + horizon_days) window is observed in data."""
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be positive; got {horizon_days}")
    snap_ts = pd.Timestamp(snapshot_date)
    max_ts = pd.Timestamp(max_data_date)
    return (snap_ts + pd.Timedelta(days=horizon_days)) <= max_ts


def assign_churn_labels(
    transactions: pd.DataFrame,
    customer_ids: Iterable[str] | pd.Series,
    snapshot_date: pd.Timestamp,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    max_data_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Assign binary churn labels for active customers at snapshot T.

    Parameters
    ----------
    transactions:
        Clean valid purchase transactions (TV1 contract: ``customer_id``,
        ``invoice_date``). Returns/cancellations must NOT be passed here.
    customer_ids:
        Unique customer IDs active in the observation window [T - lookback, T).
    snapshot_date:
        Prediction timestamp T.
    horizon_days:
        Future label horizon in days (default 30).
    max_data_date:
        Latest observed timestamp in the full transaction dataset. Defaults to
        ``transactions["invoice_date"].max()``.

    Returns
    -------
    pd.DataFrame
        Columns ``["customer_id", "snapshot_date", "churn"]`` where ``churn``
        has nullable ``Int64`` dtype (``0``, ``1``, or ``pd.NA``).
    """
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be positive; got {horizon_days}")

    snap_ts = pd.Timestamp(snapshot_date)
    customers = pd.Series(list(customer_ids), dtype="string").dropna().drop_duplicates().sort_values(kind="stable")
    result = pd.DataFrame({
        "customer_id": customers.reset_index(drop=True),
        "snapshot_date": pd.Series(snap_ts, index=range(len(customers)), dtype="datetime64[ns]"),
    })
    if result.empty:
        result["churn"] = pd.Series(dtype="Int64")
        return result

    if max_data_date is None:
        if transactions.empty:
            result["churn"] = pd.Series([pd.NA] * len(result), dtype="Int64")
            return result
        max_ts = pd.Timestamp(transactions["invoice_date"].max())
    else:
        max_ts = pd.Timestamp(max_data_date)

    if not has_complete_label_window(snap_ts, max_ts, horizon_days=horizon_days):
        result["churn"] = pd.Series([pd.NA] * len(result), dtype="Int64")
        return result

    window_end = snap_ts + pd.Timedelta(days=horizon_days)
    future_mask = (transactions["invoice_date"] >= snap_ts) & (transactions["invoice_date"] < window_end)
    returning_customers = set(transactions.loc[future_mask, "customer_id"].dropna().astype(str))
    churn_values = [0 if cid in returning_customers else 1 for cid in result["customer_id"]]
    result["churn"] = pd.Series(churn_values, dtype="Int64")
    return result


def validate_temporal_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> None:
    """Enforce zero label-window leakage and identical schema across splits."""
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be positive; got {horizon_days}")

    splits = {"train": train_df, "val": val_df, "test": test_df}
    for name, df in splits.items():
        if df.empty:
            raise ValueError(f"Split '{name}' is empty")
        if "snapshot_date" not in df.columns or "churn" not in df.columns:
            raise ValueError(f"Split '{name}' missing required columns 'snapshot_date' or 'churn'")
        if df["churn"].isna().any():
            raise ValueError(f"Split '{name}' contains unlabeled (NA) churn rows")

    ref_cols = list(train_df.columns)
    ref_dtypes = {c: str(t) for c, t in train_df.dtypes.items()}
    for name in ("val", "test"):
        if list(splits[name].columns) != ref_cols:
            raise ValueError(f"Split '{name}' columns differ from train")
        cur_dtypes = {c: str(t) for c, t in splits[name].dtypes.items()}
        if cur_dtypes != ref_dtypes:
            raise ValueError(f"Split '{name}' dtypes differ from train: {cur_dtypes} vs {ref_dtypes}")

    train_dates = set(train_df["snapshot_date"].unique())
    val_dates = set(val_df["snapshot_date"].unique())
    test_dates = set(test_df["snapshot_date"].unique())
    if not (train_dates.isdisjoint(val_dates) and train_dates.isdisjoint(test_dates) and val_dates.isdisjoint(test_dates)):
        raise ValueError("Snapshot dates overlap across train/val/test splits")

    horizon_delta = pd.Timedelta(days=horizon_days)
    train_label_end = pd.Timestamp(train_df["snapshot_date"].max()) + horizon_delta
    val_start = pd.Timestamp(val_df["snapshot_date"].min())
    val_label_end = pd.Timestamp(val_df["snapshot_date"].max()) + horizon_delta
    test_start = pd.Timestamp(test_df["snapshot_date"].min())

    if train_label_end > val_start:
        raise ValueError(
            f"Label-window leakage between train and val: "
            f"train label window ends {train_label_end} > val starts {val_start}"
        )
    if val_label_end > test_start:
        raise ValueError(
            f"Label-window leakage between val and test: "
            f"val label window ends {val_label_end} > test starts {test_start}"
        )


def _select_auto_cutoffs(
    labeled_dates: list[pd.Timestamp],
    horizon_days: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Select temporal train_end and val_end from sorted labeled snapshot dates."""
    n = len(labeled_dates)
    if n < 3:
        raise ValueError(f"Need at least 3 labeled snapshot dates for train/val/test split; got {n}")

    # Default fixed cutoffs when running on the full UCI Online Retail II timeline
    if DEFAULT_TRAIN_END in labeled_dates and DEFAULT_VAL_END in labeled_dates:
        if labeled_dates[0] <= DEFAULT_TRAIN_END < DEFAULT_VAL_END < labeled_dates[-1]:
            return DEFAULT_TRAIN_END, DEFAULT_VAL_END

    horizon_delta = pd.Timedelta(days=horizon_days)
    t_idx = max(0, min(n - 3, int(round(n * train_ratio)) - 1))
    v_idx = max(t_idx + 1, min(n - 2, int(round(n * (train_ratio + val_ratio))) - 1))

    # Adjust backward if a short month (e.g. Feb) would violate label-window separation
    while t_idx > 0 and labeled_dates[t_idx] + horizon_delta > labeled_dates[t_idx + 1]:
        t_idx -= 1
    if v_idx <= t_idx:
        v_idx = t_idx + 1
    while v_idx < n - 1 and labeled_dates[v_idx] + horizon_delta > labeled_dates[v_idx + 1]:
        v_idx += 1
    if v_idx >= n - 1:
        raise ValueError("Cannot find leakage-free train/val/test split boundaries for given snapshot dates")
    return labeled_dates[t_idx], labeled_dates[v_idx]


def temporal_train_val_test_split(
    snapshots: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    train_end: pd.Timestamp | str | None = None,
    val_end: pd.Timestamp | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split labeled snapshots chronologically into train, validation, and test sets.

    Unlabeled snapshots (``churn.isna()``) are excluded from all three splits.
    Strict label-window non-overlap is verified via :func:`validate_temporal_split`.
    """
    labeled = snapshots.loc[snapshots["churn"].notna()].copy()
    unlabeled_dates = sorted(
        pd.Timestamp(d) for d in snapshots.loc[snapshots["churn"].isna(), "snapshot_date"].unique()
    )
    labeled_dates = sorted(pd.Timestamp(d) for d in labeled["snapshot_date"].unique())
    if len(labeled_dates) < 3:
        raise ValueError(f"Need at least 3 labeled snapshot dates to split; found {len(labeled_dates)}")

    if train_end is None or val_end is None:
        auto_train_end, auto_val_end = _select_auto_cutoffs(labeled_dates, horizon_days=horizon_days)
        train_end_ts = pd.Timestamp(train_end) if train_end is not None else auto_train_end
        val_end_ts = pd.Timestamp(val_end) if val_end is not None else auto_val_end
    else:
        train_end_ts = pd.Timestamp(train_end)
        val_end_ts = pd.Timestamp(val_end)

    train_df = labeled.loc[labeled["snapshot_date"] <= train_end_ts].reset_index(drop=True)
    val_df = labeled.loc[
        (labeled["snapshot_date"] > train_end_ts) & (labeled["snapshot_date"] <= val_end_ts)
    ].reset_index(drop=True)
    test_df = labeled.loc[labeled["snapshot_date"] > val_end_ts].reset_index(drop=True)

    validate_temporal_split(train_df, val_df, test_df, horizon_days=horizon_days)

    horizon_delta = pd.Timedelta(days=horizon_days)
    metadata: dict[str, Any] = {
        "horizon_days": horizon_days,
        "train_end": train_end_ts.isoformat(),
        "val_end": val_end_ts.isoformat(),
        "unlabeled_snapshot_dates": [d.isoformat() for d in unlabeled_dates],
        "unlabeled_rows": int(snapshots["churn"].isna().sum()),
        "splits": {},
    }
    total_labeled = len(labeled)
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        dates = sorted(pd.Timestamp(d) for d in df["snapshot_date"].unique())
        metadata["splits"][name] = {
            "rows": int(len(df)),
            "share_of_labeled": float(len(df) / total_labeled),
            "unique_customers": int(df["customer_id"].nunique()),
            "snapshot_count": len(dates),
            "snapshot_start": dates[0].isoformat(),
            "snapshot_end": dates[-1].isoformat(),
            "label_window_end": (dates[-1] + horizon_delta).isoformat(),
            "churn_rate": float(df["churn"].astype(float).mean()),
            "churn_positive": int((df["churn"] == 1).sum()),
            "churn_negative": int((df["churn"] == 0).sum()),
        }
    return train_df, val_df, test_df, metadata


def analyze_horizon_sensitivity(
    transactions: pd.DataFrame,
    snapshot_dates: Iterable[pd.Timestamp],
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    horizons: tuple[int, ...] = (30, 60, 90),
) -> pd.DataFrame:
    """Evaluate churn rates across multiple future horizons (e.g. 30, 60, 90 days).

    Used purely for methodological sensitivity analysis and reporting; does not
    alter the primary 90/30 contract.
    """
    max_ts = pd.Timestamp(transactions["invoice_date"].max())
    records: list[dict[str, Any]] = []
    for snap in snapshot_dates:
        snap_ts = pd.Timestamp(snap)
        hist_mask = (
            (transactions["invoice_date"] >= snap_ts - pd.Timedelta(days=lookback_days))
            & (transactions["invoice_date"] < snap_ts)
        )
        active_ids = transactions.loc[hist_mask, "customer_id"].dropna().unique()
        row: dict[str, Any] = {
            "snapshot_date": snap_ts,
            "active_customers": int(len(active_ids)),
        }
        for h in horizons:
            labeled = assign_churn_labels(
                transactions=transactions,
                customer_ids=active_ids,
                snapshot_date=snap_ts,
                horizon_days=h,
                max_data_date=max_ts,
            )
            col = f"churn_rate_{h}d"
            if labeled.empty or labeled["churn"].isna().all():
                row[col] = np.nan
            else:
                row[col] = float(labeled["churn"].astype(float).mean())
        records.append(row)
    return pd.DataFrame(records)
