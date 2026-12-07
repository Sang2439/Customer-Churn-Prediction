"""Compatibility re-export of TV2 churn labeling utilities.

The canonical implementation lives in ``src.data.churn_labeling`` (per the
project handbook TV2 handover list). This module re-exports the exact same
symbols so imports from ``src.models.churn_labeling`` (per the repository
README layout) remain fully compatible with zero code duplication.
"""

from src.data.churn_labeling import (
    DEFAULT_HORIZON_DAYS,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_TRAIN_END,
    DEFAULT_VAL_END,
    analyze_horizon_sensitivity,
    assign_churn_labels,
    generate_monthly_snapshots,
    has_complete_label_window,
    temporal_train_val_test_split,
    validate_temporal_split,
)

__all__ = [
    "DEFAULT_HORIZON_DAYS",
    "DEFAULT_LOOKBACK_DAYS",
    "DEFAULT_TRAIN_END",
    "DEFAULT_VAL_END",
    "analyze_horizon_sensitivity",
    "assign_churn_labels",
    "generate_monthly_snapshots",
    "has_complete_label_window",
    "temporal_train_val_test_split",
    "validate_temporal_split",
]
