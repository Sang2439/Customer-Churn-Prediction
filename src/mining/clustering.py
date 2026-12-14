"""Train-only log-RFM clustering and out-of-time segment profiling.

Run: python -m src.mining.clustering
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.data.feature_engineering import validate_feature_frame
from src.data.churn_labeling import validate_temporal_split
from src.data.preprocessing import PROJECT_ROOT

RFM_COLUMNS = ["recency", "frequency", "monetary"]
RANDOM_STATE = 42


def fit_rfm_clustering(train: pd.DataFrame, sample_size: int = 5000,
                       random_state: int = RANDOM_STATE):
    """Select k=2..8 by train silhouette on one fixed sample; never read churn.

    Every row is a customer-month, so frequent appearances of the same customer
    receive repeated weight. PCA is for illustration only and is fit on train.
    """
    values = train[RFM_COLUMNS].astype(float)
    if not np.isfinite(values).all().all() or (values < 0).any().any():
        raise ValueError("RFM must be finite and nonnegative")
    if sample_size < 9:
        raise ValueError("silhouette sample_size must be >= 9")
    if len(values.drop_duplicates()) < 8 or len(values) < 9:
        raise ValueError("Need >=9 rows and >=8 distinct RFM points for k=2..8")
    preprocessing = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    transformed = preprocessing.fit_transform(values)
    sample = np.random.default_rng(random_state).choice(
        len(values), min(sample_size, len(values)), replace=False
    )
    candidates, records = {}, []
    # Avoid excessive OpenMP threads on desktop machines and stabilize execution.
    with threadpool_limits(limits=1):
        for k in range(2, 9):
            model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
            labels = model.fit_predict(transformed)
            sampled_labels = labels[sample]
            score = (silhouette_score(transformed[sample], sampled_labels)
                     if 1 < len(np.unique(sampled_labels)) < len(sample) else np.nan)
            counts = np.bincount(labels, minlength=k)
            records.append({"k": k, "silhouette": score,
                            "inertia": model.inertia_,
                            "min_cluster_rows": int(counts.min()),
                            "max_cluster_rows": int(counts.max()),
                            "silhouette_sample_rows": len(sample)})
            candidates[k] = model
    scores = pd.DataFrame(records)
    ranked = scores.dropna(subset=["silhouette"]).sort_values(
        ["silhouette", "k"], ascending=[False, True]
    )
    if ranked.empty:
        raise ValueError("No valid silhouette scores; inspect the RFM distribution")
    best_k = int(ranked.iloc[0]["k"])
    pipeline = Pipeline(preprocessing.steps + [("kmeans", candidates[best_k])])
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(transformed)
    return pipeline, pca, scores


def profile_segments(segments: pd.DataFrame) -> pd.DataFrame:
    """Original-scale profiles per split; unlabeled churn rates remain NaN."""
    grouped = segments.groupby(["split", "cluster"], sort=True)
    profiles = grouped.agg(
        snapshot_rows=("customer_id", "size"),
        unique_customers=("customer_id", "nunique"),
        labeled_rows=("churn", "count"),
        churn_positive=("churn", "sum"),
        churn_rate=("churn", "mean"),
        recency_mean=("recency", "mean"), recency_median=("recency", "median"),
        frequency_mean=("frequency", "mean"), frequency_median=("frequency", "median"),
        monetary_mean=("monetary", "mean"), monetary_median=("monetary", "median"),
    ).reset_index()
    profiles["share_in_split"] = profiles["snapshot_rows"] / profiles.groupby("split")["snapshot_rows"].transform("sum")
    return profiles


def run_clustering(root: Path = PROJECT_ROOT, sample_size: int = 5000) -> dict:
    root = Path(root)
    frames = {name: pd.read_parquet(root / "data/features" / f"{name}.parquet")
              for name in ("train", "val", "test")}
    snapshot = pd.read_parquet(root / "data/features/customer_snapshot.parquet")
    for frame in frames.values():
        validate_feature_frame(frame, require_labels=True)
    validate_feature_frame(snapshot, require_labels=False)
    validate_temporal_split(frames["train"], frames["val"], frames["test"])
    # Assert that splits reconcile with exactly the labeled source rows.
    keys = ["customer_id", "snapshot_date"]
    expected = snapshot.loc[snapshot.churn.notna()].sort_values(keys).reset_index(drop=True)
    actual = pd.concat(list(frames.values())).sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, actual)
    pipeline, pca, scores = fit_rfm_clustering(frames["train"], sample_size)
    segments = snapshot.copy()
    split_map = pd.concat([f[keys].assign(split=name) for name, f in frames.items()])
    segments = segments.merge(split_map, on=keys, how="left", validate="one_to_one")
    segments["split"] = segments["split"].fillna("unlabeled_current")
    with threadpool_limits(limits=1):
        segments["cluster"] = pipeline.predict(segments[RFM_COLUMNS])
    coordinates = pca.transform(pipeline[:-1].transform(segments[RFM_COLUMNS]))
    segments[["pca_1", "pca_2"]] = coordinates
    profiles = profile_segments(segments)
    output, models, figures = root / "outputs", root / "models", root / "reports/figures"
    for directory in (output, models, figures):
        directory.mkdir(parents=True, exist_ok=True)
    segments.to_csv(output / "customer_segments.csv", index=False)
    profiles.to_csv(output / "cluster_profiles.csv", index=False)
    scores.to_csv(output / "cluster_scores.csv", index=False)
    joblib.dump(pipeline, models / "clustering_pipeline.joblib")
    joblib.dump(pca, models / "clustering_pca.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(scores.k, scores.silhouette, "o-")
    axes[0].set(xlabel="k", ylabel="Train silhouette (fixed sample)")
    axes[1].plot(scores.k, scores.inertia, "o-")
    axes[1].set(xlabel="k", ylabel="Train inertia")
    fig.tight_layout()
    fig.savefig(figures / "dm_01_k_selection.png", dpi=150)
    plt.close(fig)
    sample = segments.loc[segments.split.eq("train")].sample(
        n=min(sample_size, len(frames["train"])), random_state=RANDOM_STATE
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster, group in sample.groupby("cluster"):
        ax.scatter(group.pca_1, group.pca_2, s=8, alpha=.35, label=f"Cluster {cluster}")
    variance = pca.explained_variance_ratio_
    ax.set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel=f"PC2 ({variance[1]:.1%})",
           title="Train log-RFM clusters projected to PCA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "dm_02_pca.png", dpi=150)
    plt.close(fig)
    train_profiles = profiles.loc[profiles.split.eq("train")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, feature in zip(axes, RFM_COLUMNS):
        ax.bar(train_profiles.cluster.astype(str), train_profiles[f"{feature}_median"])
        ax.set(title=f"Median {feature} (original units)", xlabel="Cluster")
    fig.tight_layout()
    fig.savefig(figures / "dm_03_profiles.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    profiles.loc[profiles.labeled_rows.gt(0)].pivot(
        index="cluster", columns="split", values="churn_rate"
    ).plot.bar(ax=ax)
    ax.set(ylabel="30-day non-purchase rate", ylim=(0, 1), title="Churn by cluster and time split")
    fig.tight_layout()
    fig.savefig(figures / "dm_04_cluster_churn.png", dpi=150)
    plt.close(fig)
    # Confirm the saved artifact can reproduce all predictions.
    restored = joblib.load(models / "clustering_pipeline.joblib")
    with threadpool_limits(limits=1):
        np.testing.assert_array_equal(restored.predict(segments[RFM_COLUMNS]), segments.cluster)
    summary = {
        "selected_k": int(pipeline.named_steps["kmeans"].n_clusters),
        "selection": "maximum train silhouette; ties prefer smaller k; churn not used",
        "features": RFM_COLUMNS, "random_state": RANDOM_STATE, "n_init": 20,
        "silhouette_sample_rows": min(sample_size, len(frames["train"])),
        "fit_rows": len(frames["train"]), "segment_rows": len(segments),
        "fit_snapshot_start": str(frames["train"].snapshot_date.min()),
        "fit_snapshot_end": str(frames["train"].snapshot_date.max()),
        "pca_explained_variance_ratio": variance.tolist(),
        "artifact_reload_predictions_match": True,
        "unique_keys": not segments.duplicated(keys).any(),
        "unlabeled_rows": int(segments.churn.isna().sum()),
    }
    (root / "reports/clustering_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--silhouette-sample-size", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(run_clustering(args.root, args.silhouette_sample_size), indent=2))


if __name__ == "__main__":
    main()
