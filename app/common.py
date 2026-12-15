"""Lớp dữ liệu dùng chung cho dashboard Streamlit (APP-01: data contract).

Nguyên tắc:
- Dashboard KHÔNG huấn luyện hay fit lại bất kỳ mô hình nào. Chỉ đọc artifact đã xuất
  của TV1-TV4 và (tùy chọn) chạy suy luận bằng ``models/best_model.joblib``.
- Mọi bảng được ghép bằng khóa ``customer_id`` + ``snapshot_date``.
- Thiếu artifact => ném ``ArtifactError`` với thông báo tiếng Việt; trang hiển thị
  thông báo thay vì lỗi traceback (xem ``require`` / ``optional``).
- Snapshot cuối (chưa đủ 30 ngày tương lai) có ``churn`` trống: không bao giờ hiển
  thị tỷ lệ churn thực tế cho các dòng này.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:  # để import được ``src.*`` khi chạy ``streamlit run``
    sys.path.insert(0, str(PROJECT_ROOT))

KEYS = ["customer_id", "snapshot_date"]
RFM = ["recency", "frequency", "monetary"]
FEATURES = [
    "recency", "frequency", "monetary", "avg_order_value", "total_quantity",
    "unique_products", "customer_age", "avg_purchase_gap", "orders_last_30_days",
    "spending_last_30_days", "cancel_count",
]
FEATURE_LABELS = {
    "recency": "Số ngày từ lần mua gần nhất (recency)",
    "frequency": "Số hóa đơn trong 90 ngày (frequency)",
    "monetary": "Chi tiêu 90 ngày, GBP (monetary)",
    "avg_order_value": "Giá trị trung bình mỗi hóa đơn, GBP",
    "total_quantity": "Tổng số lượng mua trong 90 ngày",
    "unique_products": "Số mã sản phẩm khác nhau trong 90 ngày",
    "customer_age": "Số ngày kể từ lần mua đầu tiên",
    "avg_purchase_gap": "Khoảng cách trung bình giữa các lần mua (ngày)",
    "orders_last_30_days": "Số hóa đơn trong 30 ngày gần nhất",
    "spending_last_30_days": "Chi tiêu 30 ngày gần nhất, GBP",
    "cancel_count": "Số hóa đơn hủy trong 90 ngày",
}
LATEST_SPLIT = "unlabeled_current"


class ArtifactError(RuntimeError):
    """Thiếu hoặc sai định dạng một artifact mà dashboard cần."""


@dataclass(frozen=True)
class Artifact:
    path: str
    owner: str
    required: tuple[str, ...]
    hint: str = ""


# ---------------------------------------------------------------------------
# Data contract: file nào, ai tạo, cột bắt buộc, cách tạo lại.
# ---------------------------------------------------------------------------
_MINING = "Chạy `python -m src.mining.run_behavior_mining` (xem README, mục TV3)."
_MODEL = "Chạy `python -m src.models.train` (xem README, mục TV4)."
ARTIFACTS: dict[str, Artifact] = {
    "segments": Artifact(
        "outputs/customer_segments.csv", "TV3",
        tuple(KEYS + FEATURES + ["churn", "split", "cluster", "pca_1", "pca_2"]), _MINING),
    "profiles": Artifact(
        "outputs/cluster_profiles.csv", "TV3",
        ("split", "cluster", "snapshot_rows", "unique_customers", "labeled_rows", "churn_rate",
         "recency_median", "frequency_median", "monetary_median", "share_in_split"), _MINING),
    "cluster_scores": Artifact(
        "outputs/cluster_scores.csv", "TV3", ("k", "silhouette", "inertia"), _MINING),
    "stability_summary": Artifact(
        "outputs/cluster_stability_summary.csv", "TV3",
        ("k", "silhouette_mean", "silhouette_std"), "Chạy `python -m src.mining.robustness`."),
    "stability_runs": Artifact(
        "outputs/cluster_stability_runs.csv", "TV3",
        ("seed", "selected_k", "ari_vs_saved_model"), "Chạy `python -m src.mining.robustness`."),
    "rules": Artifact(
        "outputs/association_rules.csv", "TV3",
        ("antecedents", "consequents", "antecedent_names", "consequent_names", "support",
         "confidence", "lift", "basket_count"), _MINING),
    "rules_temporal": Artifact(
        "outputs/association_rules_temporal.csv", "TV3",
        ("antecedents", "consequents", "confidence_early", "confidence_later",
         "lift_early", "lift_later", "retains_thresholds"),
        "Chạy `python -m src.mining.robustness`."),
    "sensitivity": Artifact(
        "outputs/association_threshold_sensitivity.csv", "TV3",
        ("min_support", "min_confidence", "frequent_itemsets", "rules"),
        "Chạy `python -m src.mining.robustness`."),
    "rule_examples": Artifact(
        "outputs/rule_application_examples.csv", "TV3",
        ("antecedent_names", "consequent_names", "action", "evaluation_kpi"), _MINING),
    "segment_actions": Artifact(
        "outputs/segment_actions.csv", "TV3",
        ("cluster", "action", "evaluation_kpi", "evidence_limit"), _MINING),
    "predictions": Artifact(
        "outputs/predictions.csv", "TV4",
        tuple(KEYS + ["churn_probability", "threshold", "churn_prediction"]), _MODEL),
    "predictions_latest": Artifact(
        "outputs/predictions_latest.csv", "TV4",
        tuple(KEYS + ["churn_probability", "threshold", "churn_prediction"]),
        "Chạy `python -m src.models.predict --input data/features/customer_snapshot.parquet "
        "--latest --output outputs/predictions_latest.csv`."),
    "metrics": Artifact(
        "outputs/model_metrics.csv", "TV4",
        ("model", "config", "features", "split", "n", "churn_rate", "threshold", "precision",
         "recall", "f1", "roc_auc", "average_precision", "tn", "fp", "fn", "tp",
         "recall_top_5pct", "recall_top_10pct", "recall_top_20pct", "selected"), _MODEL),
    "importance": Artifact(
        "outputs/feature_importance.csv", "TV4",
        ("feature", "mean_ap_drop", "std_ap_drop"), _MODEL),
}
MODEL_PATH = "models/best_model.joblib"


# ---------------------------------------------------------------------------
# Đọc file
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float) -> pd.DataFrame:  # mtime chỉ để làm khóa cache
    return pd.read_csv(path, dtype={"customer_id": "string"}, low_memory=False)


def load(key: str) -> pd.DataFrame:
    """Đọc và kiểm tra một artifact CSV theo data contract."""
    spec = ARTIFACTS[key]
    path = PROJECT_ROOT / spec.path
    if not path.exists():
        raise ArtifactError(f"Thiếu file `{spec.path}` ({spec.owner}). {spec.hint}")
    try:
        frame = _read_csv(str(path), path.stat().st_mtime).copy()
    except Exception as exc:  # file hỏng/không đọc được
        raise ArtifactError(f"Không đọc được `{spec.path}`: {exc}") from exc
    missing = [c for c in spec.required if c not in frame.columns]
    if missing:
        raise ArtifactError(
            f"`{spec.path}` thiếu cột bắt buộc {missing} theo data contract ({spec.owner}).")
    if "snapshot_date" in frame.columns:
        frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])
    return frame


def require(*keys: str):
    """Tải artifact bắt buộc; nếu lỗi thì báo trên giao diện và dừng trang (không traceback)."""
    try:
        frames = [load(k) for k in keys]
    except ArtifactError as exc:
        st.error(f"Không thể hiển thị trang này: {exc}")
        st.info("Kiểm tra bạn đã chạy pipeline của các thành viên trước, hoặc `git pull` "
                "để lấy các file trong `outputs/`.")
        st.stop()
    return frames[0] if len(frames) == 1 else frames


def optional(key: str, note: str | None = None) -> pd.DataFrame | None:
    """Tải artifact không bắt buộc; thiếu thì trả None và hiện cảnh báo nhẹ."""
    try:
        return load(key)
    except ArtifactError as exc:
        st.warning(f"{note or 'Một phần của trang không hiển thị được.'} ({exc})")
        return None


def load_json(relative: str) -> dict | list | None:
    path = PROJECT_ROOT / relative
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def figure_path(name: str) -> Path | None:
    path = PROJECT_ROOT / "reports" / "figures" / name
    return path if path.exists() else None


# ---------------------------------------------------------------------------
# Luật kết hợp
# ---------------------------------------------------------------------------
def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        out = json.loads(value)
        return out if isinstance(out, list) else [out]
    except (TypeError, ValueError):
        return []


@st.cache_data(show_spinner=False)
def _parse_rules(rules: pd.DataFrame) -> pd.DataFrame:
    out = rules.copy()
    for col in ["antecedents", "consequents", "antecedent_names", "consequent_names"]:
        out[col] = out[col].map(_json_list)
    out["antecedent_text"] = out["antecedent_names"].map(" + ".join)
    out["consequent_text"] = out["consequent_names"].map(" + ".join)
    out["n_antecedents"] = out["antecedents"].map(len)
    return out


def load_rules() -> pd.DataFrame:
    return _parse_rules(load("rules"))


def product_names(rules: pd.DataFrame) -> dict[str, str]:
    """Bảng mã -> tên sản phẩm lấy từ các luật (mã vẫn là định danh khai phá)."""
    mapping: dict[str, str] = {}
    for codes, names in zip(rules["antecedents"], rules["antecedent_names"]):
        mapping.update(zip(codes, names))
    for codes, names in zip(rules["consequents"], rules["consequent_names"]):
        mapping.update(zip(codes, names))
    return mapping


# ---------------------------------------------------------------------------
# Mô hình + điểm dự đoán
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_model(path: str, mtime: float):
    import joblib

    return joblib.load(path)


def load_model():
    path = PROJECT_ROOT / MODEL_PATH
    if not path.exists():
        raise ArtifactError(f"Thiếu mô hình `{MODEL_PATH}` (TV4). {_MODEL}")
    try:
        return _load_model(str(path), path.stat().st_mtime)
    except Exception as exc:
        raise ArtifactError(
            f"Không nạp được `{MODEL_PATH}` ({type(exc).__name__}). Dùng Python 3.12 và đúng phiên "
            "bản thư viện trong `requirements.txt`.") from exc


def _file_token(key: str) -> float:
    path = PROJECT_ROOT / ARTIFACTS[key].path
    return path.stat().st_mtime if path.exists() else -1.0


@st.cache_data(show_spinner=False)
def _build_scores(token: tuple) -> tuple[pd.DataFrame, list[str]]:
    """Ghép phân khúc + đặc trưng + xác suất churn theo (customer_id, snapshot_date)."""
    notes: list[str] = []
    seg = load("segments")
    pred = load("predictions")[KEYS + ["churn_probability", "threshold", "churn_prediction"]]
    pred = pred.assign(score_source="outputs/predictions.csv (TV4, tập test)")
    parts = [pred]

    latest_rows = seg.loc[seg["split"].eq(LATEST_SPLIT)]
    if not latest_rows.empty:
        try:
            latest = load("predictions_latest")[
                KEYS + ["churn_probability", "threshold", "churn_prediction"]]
            latest = latest.assign(score_source="outputs/predictions_latest.csv (TV4, snapshot cuối)")
            parts.append(latest)
        except ArtifactError:
            try:  # suy luận bằng mô hình đã lưu, không huấn luyện lại
                from src.models.predict import predict_frame

                scored = predict_frame(load_model(), latest_rows)
                scored = scored.assign(score_source="mô hình đã lưu (suy luận trực tiếp, snapshot cuối)")
                parts.append(scored)
                notes.append("Chưa có `outputs/predictions_latest.csv`; điểm của snapshot cuối được "
                             "tính bằng mô hình đã lưu (chỉ suy luận).")
            except Exception as exc:
                notes.append("Không có điểm dự đoán cho snapshot cuối "
                             f"(thiếu `predictions_latest.csv` và không chạy được mô hình: {exc}).")

    scores = pd.concat(parts, ignore_index=True)
    if scores.duplicated(KEYS).any():
        raise ArtifactError("Điểm dự đoán có khóa (customer_id, snapshot_date) bị trùng.")
    merged = seg.merge(scores, on=KEYS, how="inner", validate="one_to_one")
    if len(merged) != len(scores):
        raise ArtifactError(
            f"{len(scores) - len(merged)} dòng dự đoán không khớp khóa với `customer_segments.csv`.")
    merged["rank_in_snapshot"] = (
        merged.groupby("snapshot_date")["churn_probability"].rank(method="first", ascending=False)
    ).astype(int)
    merged["snapshot_size"] = merged.groupby("snapshot_date")["customer_id"].transform("size")
    merged["risk_percentile"] = merged["rank_in_snapshot"] / merged["snapshot_size"]
    return merged, notes


def load_scores() -> tuple[pd.DataFrame, list[str]]:
    token = (_file_token("segments"), _file_token("predictions"),
             _file_token("predictions_latest"), (PROJECT_ROOT / MODEL_PATH).exists())
    return _build_scores(token)


def explain_rows(model, frame: pd.DataFrame) -> pd.DataFrame:
    """TreeSHAP gốc của XGBoost (không cần thư viện ``shap``), đơn vị log-odds.

    Trả về một dòng cho mỗi (khách, đặc trưng). Cột ``contribution`` > 0 nghĩa là đặc trưng
    đẩy xác suất churn lên so với mức nền của mô hình. Đây là giải thích hành vi của mô hình,
    không phải nguyên nhân khiến khách ngừng mua.
    """
    import xgboost as xgb

    features = list(model.feature_names_in_)
    pre = model[:-1]
    transformed = np.asarray(pre.transform(frame[features]), dtype=float)
    booster = model[-1].get_booster()
    contribs = booster.predict(xgb.DMatrix(transformed), pred_contribs=True)
    values = contribs[:, :-1].copy()
    indicator = getattr(pre.named_steps.get("imputer"), "indicator_", None)
    if indicator is not None:  # cờ "thiếu giá trị" cộng gộp về đặc trưng gốc
        for offset, source in enumerate(indicator.features_):
            values[:, source] += values[:, len(features) + offset]
    values = values[:, : len(features)]
    rows = []
    for i in range(len(frame)):
        for j, name in enumerate(features):
            rows.append({"row": i, "feature": name, "value": frame.iloc[i][name],
                         "contribution": float(values[i, j])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Định dạng, mô tả cụm, biểu đồ
# ---------------------------------------------------------------------------
def fmt_num(x, nd: int = 1) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x):
        return "—"
    text = f"{x:,.{nd}f}"
    return text.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_int(x) -> str:
    return fmt_num(x, 0)


def fmt_pct(x, nd: int = 1) -> str:
    return "—" if pd.isna(x) else fmt_num(float(x) * 100, nd) + "%"


def fmt_gbp(x) -> str:
    return "—" if pd.isna(x) else "£" + fmt_num(x, 0)


def fmt_date(x) -> str:
    return pd.Timestamp(x).strftime("%d/%m/%Y")


def actual_label(churn) -> str:
    """Nhãn thực tế dạng chữ; snapshot chưa đủ 30 ngày tương lai không có nhãn."""
    if pd.isna(churn):
        return "Chưa có nhãn"
    return "Churn" if int(churn) == 1 else "Có mua lại trong 30 ngày"


def cluster_name(cluster) -> str:
    return f"Cụm {int(cluster)}"


def cluster_colors(clusters) -> dict[str, str]:
    palette = ["#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#14b8a6", "#ec4899", "#64748b"]
    return {cluster_name(c): palette[i % len(palette)] for i, c in enumerate(sorted(set(clusters)))}


def cluster_descriptions(seg: pd.DataFrame) -> dict[int, str]:
    """Mô tả trung tính từ trung vị RFM trên tập train (README: mã cụm không có thứ tự tốt/xấu)."""
    train = seg.loc[seg["split"].eq("train")]
    if train.empty:
        return {}
    base = train[RFM].median()

    def compare(value: float, ref: float, up: str, down: str) -> str:
        if np.isclose(value, ref):
            return "xấp xỉ trung vị chung"
        return up if value > ref else down

    out: dict[int, str] = {}
    for cluster, grp in train.groupby("cluster"):
        med = grp[RFM].median()
        out[int(cluster)] = (
            f"Trung vị R = {fmt_num(med['recency'], 1)} ngày "
            f"({compare(med['recency'], base['recency'], 'mua gần nhất xa hơn', 'mua gần nhất gần hơn')}), "
            f"F = {fmt_num(med['frequency'], 1)} hóa đơn "
            f"({compare(med['frequency'], base['frequency'], 'tần suất cao hơn', 'tần suất thấp hơn')}), "
            f"M = {fmt_gbp(med['monetary'])} "
            f"({compare(med['monetary'], base['monetary'], 'chi tiêu cao hơn', 'chi tiêu thấp hơn')}). "
            "So với trung vị chung của tập train."
        )
    return out


def snapshot_options(frame: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(frame["snapshot_date"].unique(), reverse=True)


def snapshot_selector(frame: pd.DataFrame, label: str = "Snapshot (ngày xét)", key: str | None = None):
    options = snapshot_options(frame)
    unlabeled = set(frame.groupby("snapshot_date")["churn"].apply(lambda s: bool(s.isna().all()))
                    .loc[lambda s: s].index)
    choice = st.selectbox(
        label, options, key=key,
        format_func=lambda d: fmt_date(d) + ("  · snapshot hiện tại, chưa có nhãn"
                                             if pd.Timestamp(d) in unlabeled else ""))
    return pd.Timestamp(choice)


def show_notes(notes: list[str]) -> None:
    for note in notes:
        st.info(note)
