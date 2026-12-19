"""Monthly test-then-train experiment on the frozen TV4 XGBoost pipeline."""
from copy import deepcopy

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.data.churn_labeling import DEFAULT_HORIZON_DAYS, validate_temporal_split
from src.data.feature_engineering import FEATURE_COLUMNS, PROJECT_ROOT, validate_feature_frame
from src.models.evaluate import evaluate
from src.models.predict import MODEL_PATH, predict_frame
from src.models.train import DATA, OUTPUTS, SEED
from src.models.replay_plots import explain, export_plots

DELAY = pd.Timedelta(days=DEFAULT_HORIZON_DAYS)
CAPACITY, SAMPLE, ROUNDS = 4096, 512, 5
STRATEGIES = ("Static", "Incremental", "Replay")


def remember(buffer, batch, now, rng):
    pool = pd.concat([buffer, batch], ignore_index=True)
    if pool.churn.isna().any() or (pool.snapshot_date + DELAY > now).any():
        raise ValueError("Replay requires mature labels")
    return pool.sample(n=min(CAPACITY, len(pool)), random_state=rng)


def update(model, batch):
    # Keep the original train-only median and missingness indicators.
    x = model[:-1].transform(batch[FEATURE_COLUMNS])
    estimator = model[-1]
    previous = estimator.get_booster()
    count = previous.num_boosted_rounds()
    estimator.set_params(n_estimators=ROUNDS)
    estimator.fit(x, batch.churn.to_numpy(dtype=int), xgb_model=previous)
    if estimator.get_booster().num_boosted_rounds() != count + ROUNDS:
        raise RuntimeError("Training continuation failed")


def metrics(pred):
    return evaluate(pred.churn.to_numpy(dtype=int), pred.churn_probability.to_numpy(),
                    pred.threshold.iloc[0])


def replay(initial, train, stream, cutoff):
    if not isinstance(initial[-1], XGBClassifier) or list(initial.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("Expected the full TV4 XGBoost pipeline")
    if stream.snapshot_date.max() > cutoff:
        raise ValueError("Snapshot beyond available observations")
    rng = np.random.default_rng(SEED)
    buffer = remember(train.iloc[:0], train, stream.snapshot_date.min(), rng)
    models = {name: deepcopy(initial) for name in STRATEGIES}
    predictions, scores, importance, history = [], [], [], []
    pending = {}

    def settle(now):
        nonlocal buffer
        for date in sorted(list(pending)):
            if date + DELAY > now:
                break
            batch, saved = pending.pop(date)
            if batch.churn.isna().any():
                raise ValueError(f"Missing mature labels for {date}")
            for name, pred in saved.items():
                pred["churn"] = batch.churn.to_numpy(dtype=int)
                scores.append(dict(strategy=name, snapshot_date=date, **metrics(pred)))
            sample = buffer.sample(n=min(SAMPLE, len(buffer)), random_state=rng)
            update(models["Incremental"], batch)
            update(models["Replay"], pd.concat([batch, sample], ignore_index=True))
            history.append(dict(snapshot_date=date, label_available=date + DELAY,
                                new_rows=len(batch), replay_rows=len(sample),
                                latest_sample=sample.snapshot_date.max(), buffer_size=len(buffer)))
            buffer = remember(buffer, batch, now, rng)

    for date, batch in stream.sort_values(["snapshot_date", "customer_id"]).groupby("snapshot_date"):
        settle(date)
        features = batch.drop(columns="churn")
        saved = {}
        for name, model in models.items():
            pred = predict_frame(model, features).assign(
                strategy=name, trees=model[-1].get_booster().num_boosted_rounds(),
                label_available=date + DELAY)
            saved[name] = pred
            predictions.append(pred)
            values = explain(model, features)
            np.testing.assert_allclose(values.base_values + values.values.sum(axis=1),
                                       model[-1].predict(model[:-1].transform(features[FEATURE_COLUMNS]),
                                                         output_margin=True), atol=1e-5)
            for feature, value in zip(FEATURE_COLUMNS, np.abs(values.values).mean(axis=0)):
                importance.append(dict(strategy=name, snapshot_date=date,
                                       feature=feature, mean_abs_shap=value))
        pending[date] = batch, saved
    settle(cutoff)
    return models, pd.concat(predictions, ignore_index=True), pd.DataFrame(scores), pd.DataFrame(
        importance), pd.DataFrame(history)


def main():
    snapshots = pd.read_parquet(DATA / "customer_snapshot.parquet")
    validate_feature_frame(snapshots)
    # Freeze TV4 boundaries even when more labeled snapshots arrive.
    train = snapshots.loc[snapshots.snapshot_date <= "2011-05-01"]
    val = snapshots.loc[snapshots.snapshot_date.between("2011-06-01", "2011-08-01")]
    stream = snapshots.loc[snapshots.snapshot_date >= "2011-09-01"]
    validate_temporal_split(train, val, stream.dropna(subset=["churn"]))
    cutoff = pd.read_parquet(PROJECT_ROOT / "data/processed/transactions.parquet",
                             columns=["invoice_date"]).invoice_date.max()
    initial = joblib.load(MODEL_PATH)
    models, pred, monthly, importance, history = replay(initial, train, stream, cutoff)
    labeled = pred.dropna(subset=["churn"])
    summary = pd.DataFrame([dict(strategy=name, **metrics(rows))
                            for name, rows in labeled.groupby("strategy", sort=False)])
    OUTPUTS.mkdir(exist_ok=True)
    for key, frame in dict(predictions=pred, monthly=monthly, summary=summary,
                           shap=importance, updates=history).items():
        frame.to_csv(OUTPUTS / f"replay_{key}.csv", index=False)
    for name, suffix in [("Incremental", "incremental"), ("Replay", "experience")]:
        joblib.dump(models[name], MODEL_PATH.with_name(f"replay_{suffix}.joblib"), compress=3)
    export_plots(initial, stream.loc[stream.snapshot_date + DELAY <= cutoff], monthly, importance)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

