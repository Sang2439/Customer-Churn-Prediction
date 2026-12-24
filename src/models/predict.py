"""Batch inference with the pipeline and validation threshold saved by train.py."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data.feature_engineering import KEY_COLUMNS, PROJECT_ROOT

MODEL_PATH = PROJECT_ROOT / "models/best_model.joblib"


def predict_frame(pipeline, frame):
    """Accept labeled or unlabeled snapshots. The target is never a predictor."""
    features = list(pipeline.feature_names_in_) ## lấy danh sách đặc trưng mà pipeline sử dụng để train
    missing = sorted(set(KEY_COLUMNS + features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing input columns: {missing}")
    if frame[KEY_COLUMNS].isna().any().any() or frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("Expected unique, non-null customer_id and snapshot_date pairs")
    result = frame[KEY_COLUMNS].copy()
    scores = pipeline.predict_proba(frame[features])[:, 1]
    result["churn_probability"] = scores
    result["threshold"] = pipeline.churn_threshold_
    result["churn_prediction"] = (scores >= pipeline.churn_threshold_).astype(int)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--input", type=Path, required=True, help="Snapshot Parquet")
    parser.add_argument("--output", type=Path, required=True, help="Prediction CSV")
    parser.add_argument("--latest", action="store_true", help="Only score the latest snapshot")
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    if args.latest:
        frame = frame.loc[frame.snapshot_date == frame.snapshot_date.max()]
    result = predict_frame(joblib.load(args.model), frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result)} rows -> {args.output}")


if __name__ == "__main__":
    main()
