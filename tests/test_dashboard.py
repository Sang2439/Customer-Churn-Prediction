"""Kiểm thử end-to-end cho dashboard (TV5): data contract, khớp khóa, trang không lỗi."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app import common as c  # noqa: E402

PAGES = ["overview", "segmentation", "behavior_mining", "churn_prediction"]


def _page_script(name):
    return f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from app.pages import {name}
{name}.render()
"""


@pytest.mark.parametrize("name", PAGES)
def test_page_renders_without_exception(name):
    at = AppTest.from_string(_page_script(name), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_entrypoint_runs():
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]


def test_scores_keys_match_and_latest_has_no_label():
    seg = c.load("segments")
    scores, _ = c.load_scores.__wrapped__() if hasattr(c.load_scores, "__wrapped__") else c.load_scores()
    assert not scores.duplicated(c.KEYS).any()
    latest = scores.loc[scores["snapshot_date"].eq(seg["snapshot_date"].max())]
    assert len(latest) == (seg["snapshot_date"] == seg["snapshot_date"].max()).sum()
    assert latest["churn"].isna().all()                      # không có nhãn thực tế cho snapshot cuối
    assert scores.loc[scores["snapshot_date"].lt(seg["snapshot_date"].max()), "churn"].notna().all()
    assert scores["churn_probability"].between(0, 1).all()


def test_integrated_probabilities_match_tv4_metrics():
    from sklearn.metrics import average_precision_score, roc_auc_score

    scores, _ = c.load_scores()
    test = scores.loc[scores["split"].eq("test")]
    metrics = c.load("metrics")
    row = metrics.loc[metrics["selected"].astype(str).eq("True") & metrics["split"].eq("test")].iloc[0]
    assert average_precision_score(test["churn"], test["churn_probability"]) == pytest.approx(
        row["average_precision"], abs=1e-4)
    assert roc_auc_score(test["churn"], test["churn_probability"]) == pytest.approx(row["roc_auc"], abs=1e-4)


def test_explanations_reconstruct_model_probability():
    scores, _ = c.load_scores()
    model = c.load_model()
    sample = scores.sample(5, random_state=0)
    exp = c.explain_rows(model, sample[c.FEATURES].astype(float))
    assert set(exp["feature"]) == set(c.FEATURES)
    # tổng đóng góp có dấu phải tương quan với điểm: hàng có điểm cao nhất có tổng lớn nhất
    totals = exp.groupby("row")["contribution"].sum().to_numpy()
    assert np.argmax(totals) == int(np.argmax(sample["churn_probability"].to_numpy()))


def test_missing_artifact_is_reported_not_crashed(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "PROJECT_ROOT", tmp_path)
    with pytest.raises(c.ArtifactError, match="Thiếu file"):
        c.load("rules")


def test_missing_column_is_reported(tmp_path, monkeypatch):
    (tmp_path / "outputs").mkdir()
    pd.DataFrame({"customer_id": ["1"]}).to_csv(tmp_path / "outputs/customer_segments.csv", index=False)
    monkeypatch.setattr(c, "PROJECT_ROOT", tmp_path)
    with pytest.raises(c.ArtifactError, match="thiếu cột"):
        c.load("segments")


@pytest.mark.parametrize("name", ["overview", "churn_prediction"])
def test_pages_survive_missing_outputs(name, tmp_path):
    """Thiếu toàn bộ outputs/: trang phải hiện thông báo, không văng exception."""
    script = f"""
import sys
sys.path.insert(0, {str(ROOT)!r})
from app import common as c
from pathlib import Path
c.PROJECT_ROOT = Path({str(tmp_path)!r})
from app.pages import {name}
{name}.render()
"""
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.error, "cần có thông báo lỗi thân thiện"
