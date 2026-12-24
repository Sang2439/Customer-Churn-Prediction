"""Train and evaluate the TV4 experiments: python -m src.models.train."""

from itertools import product

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.churn_labeling import DEFAULT_HORIZON_DAYS, validate_temporal_split
from src.data.feature_engineering import FEATURE_COLUMNS, PROJECT_ROOT, validate_feature_frame
from src.models.evaluate import evaluate, feature_importance, select_threshold
from src.models.predict import MODEL_PATH, predict_frame

SEED = 42
RFM = ["recency", "frequency", "monetary"]
DATA = PROJECT_ROOT / "data/features"
OUTPUTS = PROJECT_ROOT / "outputs"

## load data
def load_split(name):
    frame = pd.read_parquet(DATA / f"{name}.parquet")
    validate_feature_frame(frame, require_labels=True)
    if frame.churn.nunique() != 2:
        raise ValueError(f"{name}: expected both churn classes")
    return frame

## tạo model train
def candidates():
    yield "Dummy", "prior", DummyClassifier(strategy="prior")
    yield "LogisticRegression", "C=1", LogisticRegression(max_iter=1000, random_state=SEED)
    yield "RandomForest", "trees=200,leaf=20", RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, random_state=SEED, n_jobs=2,
    )
    for depth, trees in product((3, 5), (80, 160)):
        yield "XGBoost", f"depth={depth},trees={trees}", XGBClassifier(
            n_estimators=trees, max_depth=depth, learning_rate=0.05,
            tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=2,
        )

## tạo pipeline
def make_pipeline(estimator):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler() if isinstance(estimator, LogisticRegression) else "passthrough"),
        ("model", estimator),
    ])

## train từng config của từng model một
def fit_trial(pipeline, train, val, columns, model, config, feature_set):
    pipeline.fit(train[columns], train.churn.to_numpy(dtype=int))
    scores = pipeline.predict_proba(val[columns])[:, 1]
    y = val.churn.to_numpy(dtype=int)
    pipeline.churn_threshold_ = select_threshold(y, scores)
    row = {
        "model": model, "config": config, "features": feature_set, "split": "val",
        **evaluate(y, scores, pipeline.churn_threshold_),
    }
    return pipeline, row

## chọn ra model tối ưu
def select_models(train, val):
    """Pick one configuration per family, then a winner among full models."""
    if train.snapshot_date.max() + pd.Timedelta(days=DEFAULT_HORIZON_DAYS) > val.snapshot_date.min():
        raise ValueError("Training labels overlap validation dates")
    trials = []
    finalists = {}

    def rank(row):
        return row["average_precision"], row["roc_auc"], row["f1"]

    for name, config, estimator in candidates():
        pipeline, row = fit_trial(
            make_pipeline(estimator), train, val, FEATURE_COLUMNS, name, config, "RFM+behavior",
        )
        trials.append(row)
        if name not in finalists or rank(row) > rank(finalists[name][1]):
            finalists[name] = pipeline, row

    winner, best = max(finalists.values(), key=lambda pair: rank(pair[1]))
    # Isolate the feature change: clone the winning configuration without fitted state.
    ablation = fit_trial(clone(winner), train, val, RFM, best["model"], best["config"], "RFM")
    finalists["ablation"] = ablation
    trials.append(ablation[1])
    for row in trials:
        row["selected"] = row is best
        row["finalist"] = any(row is other for _, other in finalists.values())
    return winner, list(finalists.values()), trials


def main():
    train, val = load_split("train"), load_split("val")
    winner, finalists, rows = select_models(train, val)
    print("Selected on validation:", next(row for row in rows if row["selected"]), flush=True)

    # All hyperparameters, feature sets and decision thresholds are now frozen.
    test = load_split("test")
    validate_temporal_split(train, val, test)
    y = test.churn.to_numpy(dtype=int)
    for pipeline, row in finalists:
        predictions = predict_frame(pipeline, test)
        scores = predictions.churn_probability.to_numpy()
        rows.append({**row, "split": "test", **evaluate(y, scores, row["threshold"])})
        if pipeline is winner:
            best_predictions = predictions.assign(churn=y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, MODEL_PATH, compress=3)
    restored = joblib.load(MODEL_PATH)
    recovered = predict_frame(restored, test.drop(columns="churn"))
    np.testing.assert_allclose(recovered.churn_probability, best_predictions.churn_probability)
    np.testing.assert_array_equal(recovered.churn_prediction, best_predictions.churn_prediction)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUTPUTS / "model_metrics.csv", index=False)
    best_predictions.to_csv(OUTPUTS / "predictions.csv", index=False)
    importance = feature_importance(restored, test[FEATURE_COLUMNS], y)
    importance.to_csv(OUTPUTS / "feature_importance.csv", index=False)
    print(metrics.loc[metrics.split == "test"].to_string(index=False))


if __name__ == "__main__":
    main()
