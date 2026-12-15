"""Check churn ranking, train-only preprocessing and the inference contract."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.models.evaluate import recall_at_top_k, select_threshold
from src.models.predict import predict_frame
from src.models.train import fit_trial, make_pipeline, select_models


def test_top_k_tie_is_independent_of_row_order():
    # One guaranteed positive, then one place shared by two tied rows.
    y, p = np.array([1, 0, 1, 0]), np.array([0.9, 0.7, 0.7, 0.2])
    assert recall_at_top_k(y, p, 50) == 0.75
    assert recall_at_top_k(y[::-1], p[::-1], 50) == 0.75
    assert recall_at_top_k(y, np.ones(4), 25) == 0.25


def test_threshold_includes_score_at_optimum():
    assert select_threshold([1, 0, 1, 0], [0.8, 0.1, 0.35, 0.2]) == 0.35


def test_reject_overlap_before_training():
    train = pd.DataFrame({"snapshot_date": pd.to_datetime(["2011-02-01"])})
    val = pd.DataFrame({"snapshot_date": pd.to_datetime(["2011-03-01"])})
    with pytest.raises(ValueError, match="overlap"):
        select_models(train, val)


def test_train_only_imputation_and_unlabeled_inference(tmp_path):
    train = pd.DataFrame({"gap": [1., 3., np.nan, 7.], "churn": [0, 0, 1, 1]})
    val = pd.DataFrame({"gap": [8., 12., 16.], "churn": [0, 1, 1]})
    model, row = fit_trial(make_pipeline(LogisticRegression()), train, val,
                           ["gap"], "LogisticRegression", "C=1", "example")
    assert model["imputer"].statistics_[0] == 3
    assert model["scaler"].mean_[0] == 3.5
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    frame = val.assign(customer_id=["a", "b", "c"], snapshot_date="2011-01-01")
    scored = predict_frame(joblib.load(path), frame.drop(columns="churn"))
    assert scored.churn_prediction.tolist() == [0, 1, 1]
    assert scored.threshold.eq(row["threshold"]).all()
    pd.testing.assert_frame_equal(scored, predict_frame(model, frame))
