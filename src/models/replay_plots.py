"""TreeSHAP in log-odds, grouped back to the original TV2 features."""
import matplotlib

matplotlib.use("Agg")  # PNG export and Streamlit workers need no GUI event loop.
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.data.feature_engineering import FEATURE_COLUMNS, PROJECT_ROOT

FIG = PROJECT_ROOT / "reports/figures"
METRICS = ["f1", "precision", "recall", "roc_auc", "average_precision"]


def explain(model, frame):
    raw = frame[FEATURE_COLUMNS].astype(float)
    data = model[:-1].transform(raw)
    explanation = shap.TreeExplainer(model[-1], model_output="raw")(data)
    parts = explanation.values.copy()
    n = len(FEATURE_COLUMNS)
    for i, source in enumerate(model["imputer"].indicator_.features_):
        parts[:, source] += parts[:, n + i]
    return shap.Explanation(values=parts[:, :n], base_values=explanation.base_values,
                            data=raw.to_numpy(), feature_names=FEATURE_COLUMNS)


def waterfall(model, frame):
    shap.plots.waterfall(explain(model, frame)[0], max_display=len(FEATURE_COLUMNS), show=False)
    return plt.gcf()


def save(fig, name):
    fig.savefig(FIG / f"replay_{name}.png", bbox_inches="tight", dpi=155)
    plt.close(fig)


def export_plots(model, test, monthly, importance):
    FIG.mkdir(parents=True, exist_ok=True)
    values = explain(model, test)
    np.random.seed(42)  # beeswarm jitter
    for name, plot in [("bar", shap.plots.bar), ("beeswarm", shap.plots.beeswarm)]:
        plot(values, max_display=len(FEATURE_COLUMNS), show=False)
        plt.xlabel("Mean |SHAP| (log-odds)" if name == "bar" else "SHAP (log-odds)")
        save(plt.gcf(), name)
    row = test.sort_values(["snapshot_date", "customer_id"]).iloc[[0]]
    fig = waterfall(model, row)
    prob = model.predict_proba(row[FEATURE_COLUMNS])[0, 1]
    fig.suptitle(f"Static · {row.customer_id.iloc[0]} · {row.snapshot_date.iloc[0]:%Y-%m-%d}"
                 f" · log-odds · p = {prob:.2%}", y=1.02)
    save(fig, "waterfall")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, metric in zip(axes.flat, METRICS):
        for (name, group), marker in zip(monthly.groupby("strategy", sort=False), ["o", "s", "^"]):
            ax.plot(group.snapshot_date.dt.strftime("%Y-%m"), group[metric],
                    label=name, marker=marker, linewidth=1.6)
        ax.set_title(metric.replace("_", " ").upper())
        ax.grid(alpha=.25)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
    fig.suptitle("Prequential scores · labeled snapshots only")
    save(fig, "metrics")

    fig, axes = plt.subplots(1, 3, figsize=(12, 5), sharey=True, layout="constrained")
    for ax, (name, group) in zip(axes, importance.groupby("strategy", sort=False)):
        table = group.pivot(index="feature", columns="snapshot_date", values="mean_abs_shap")
        im = ax.imshow(table, aspect="auto", cmap="Blues", vmin=0, vmax=importance.mean_abs_shap.max())
        ax.set_xticks(range(len(table.columns)), table.columns.strftime("%Y-%m"), rotation=40)
        ax.set_yticks(range(len(table)), table.index)
        ax.set_title(name)
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if im.norm(value) > .55 else "#102847")
    fig.colorbar(im, ax=axes, label="Mean |SHAP| (log-odds)")
    save(fig, "shap_time")
