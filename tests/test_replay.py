"""Regression checks on actual TV4 data and the offline experiment."""
import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.replay import CAPACITY, DELAY, ROUNDS, SAMPLE, replay, remember
from src.models.replay_plots import FIG
from src.models.train import DATA, OUTPUTS, MODEL_PATH


def test_delayed_labels_and_frozen_baseline():
    if not (DATA / "customer_snapshot.parquet").exists():
        pytest.skip("Run TV2 to test label delay on real batches")
    data = pd.read_parquet(DATA / "customer_snapshot.parquet")
    train = data[data.snapshot_date <= "2011-05-01"]
    stream = data[data.snapshot_date.between("2011-09-01", "2011-10-01")]
    model = joblib.load(MODEL_PATH)
    start = model[-1].get_booster().num_boosted_rounds()
    cutoff = pd.Timestamp("2011-10-01")
    with pytest.raises(ValueError, match="mature"):
        remember(train.iloc[:0], stream, cutoff, np.random.default_rng(42))
    models, pred, scores, shap, history = replay(model, train, stream.iloc[::-1], cutoff)
    assert len(history) == 1 and history.iloc[0].label_available == cutoff
    assert history.iloc[0].latest_sample < history.iloc[0].snapshot_date
    assert history.iloc[0].buffer_size <= CAPACITY and history.iloc[0].replay_rows == SAMPLE
    assert len(scores) == 3 and scores.snapshot_date.max() == stream.snapshot_date.min()
    assert pred.loc[pred.snapshot_date == cutoff, "churn"].isna().all()
    first = pred[pred.snapshot_date < cutoff]
    assert first.groupby("customer_id").churn_probability.nunique().eq(1).all()
    assert shap[shap.snapshot_date < cutoff].groupby("feature").mean_abs_shap.nunique().eq(1).all()
    for strategy, fitted in models.items():
        expected = start if strategy == "Static" else start + ROUNDS
        assert fitted[-1].get_booster().num_boosted_rounds() == expected
        np.testing.assert_array_equal(fitted["imputer"].statistics_, model["imputer"].statistics_)


def test_exported_run():
    path = OUTPUTS / "replay_predictions.csv"
    if not path.exists():
        pytest.skip("Run python -m src.models.replay to test exported artifacts")
    pred = pd.read_csv(path)
    orig = pd.read_csv(OUTPUTS / "predictions.csv")
    keys = ["customer_id", "snapshot_date"]
    static = pred[pred.strategy == "Static"].set_index(keys)
    np.testing.assert_allclose(static.loc[orig.set_index(keys).index, "churn_probability"],
                               orig.churn_probability, atol=1e-6)
    assert pred.groupby(keys).strategy.nunique().eq(3).all()
    for suffix in ("incremental", "experience"):
        saved = joblib.load(MODEL_PATH.with_name(f"replay_{suffix}.joblib"))
        assert saved[-1].get_booster().num_boosted_rounds() > static.trees.iloc[0]
    for plot in ("metrics", "shap_time", "bar", "beeswarm", "waterfall"):
        assert (FIG / f"replay_{plot}.png").stat().st_size > 1000


def test_waterfall_selection():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("from app.pages import churn_prediction as p\np.render()",
                              default_timeout=180).run()
    app.checkbox(key="show_waterfall").check().run()
    assert not app.exception and not app.error
    assert any("sigmoid" in caption.value for caption in app.caption)

