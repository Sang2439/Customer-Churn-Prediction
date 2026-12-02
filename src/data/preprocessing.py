"""TV1: profile Online Retail II, clean line items, and export audited Parquet.

Run from the project root: python -m src.data.preprocessing
The input workbook is read only. No customer features or labels are produced.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHEETS = ("Year 2009-2010", "Year 2010-2011")
COLUMN_MAP = {
    "Invoice": "invoice_id", "StockCode": "product_id",
    "Description": "product_name", "Quantity": "quantity",
    "InvoiceDate": "invoice_date", "Price": "unit_price",
    "Customer ID": "customer_id", "Country": "country",
}
BASE_COLUMNS = list(COLUMN_MAP.values())
OUTPUT_COLUMNS = BASE_COLUMNS + ["total_amount"]
STRING_COLUMNS = ["invoice_id", "product_id", "product_name", "customer_id", "country"]
MISSING_TOKENS = {"nan", "none", "null", "na", "n/a", "<na>", "nat"}
# An explicit candidate list, with observed description evidence required per code.
# Unknown codes are retained; suffix letters never by themselves imply exclusion.
NON_MERCHANDISE = {
    "POST": r"POSTAGE|POSTAL", "DOT": r"DOTCOM POSTAGE",
    "M": r"MANUAL", "D": r"DISCOUNT", "C2": r"CARRIAGE",
    "BANK CHARGES": r"BANK CHARGES", "ADJUST": r"ADJUST",
    "ADJUST2": r"ADJUST", "TEST001": r"TEST", "TEST002": r"TEST",
    "CRUK": r"CRUK|COMMISSION", "B": r"BAD DEBT",
    "S": r"SAMPLES", "m": r"MANUAL", "AMAZONFEE": r"AMAZON FEE",
    "gift_0001_10": r"GIFT VOUCHER", "gift_0001_20": r"GIFT VOUCHER",
    "gift_0001_30": r"GIFT VOUCHER", "gift_0001_40": r"GIFT VOUCHER",
    "gift_0001_50": r"GIFT VOUCHER", "gift_0001_70": r"GIFT VOUCHER",
    "gift_0001_80": r"GIFT VOUCHER",
}
DEPENDENCIES = ["pandas", "numpy", "openpyxl", "pyarrow", "matplotlib", "seaborn",
                "jupyter", "ipykernel", "nbformat", "nbconvert", "pytest"]


def sha256_file(path: Path) -> str:
    """Hash a file without loading its whole content into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_versions() -> dict[str, str]:
    """Record actual interpreter and installed package versions."""
    versions = {"python": platform.python_version()}
    for package in DEPENDENCIES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def validate_raw_schema(frame: pd.DataFrame) -> None:
    """Reject missing, extra, or repeated raw columns with an actionable error."""
    missing = set(COLUMN_MAP) - set(frame.columns)
    extra = set(frame.columns) - set(COLUMN_MAP)
    if missing or extra or frame.columns.duplicated().any():
        raise ValueError(f"Raw schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}, "
                         f"columns={list(frame.columns)}")


def load_raw_data(path: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Read each expected sheet once, validating all sheets before concatenation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input workbook does not exist: {path}")
    frames, metadata = [], []
    with pd.ExcelFile(path, engine="openpyxl") as workbook:
        if set(workbook.sheet_names) != set(SHEETS) or len(workbook.sheet_names) != 2:
            raise ValueError(f"Expected sheets {SHEETS}; found {workbook.sheet_names}. "
                             "No unexpected sheet will be silently skipped.")
        for sheet in workbook.sheet_names:
            LOGGER.info("Reading sheet %s", sheet)
            # Preserve empty strings and textual missing tokens for raw profiling.
            frame = pd.read_excel(workbook, sheet_name=sheet, keep_default_na=False)
            validate_raw_schema(frame)
            frame = frame[list(COLUMN_MAP)]
            metadata.append({"name": sheet, "rows": len(frame),
                             "columns": list(frame.columns),
                             "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
                             "duplicates": int(frame.duplicated().sum())})
            frames.append(frame)
    return pd.concat(frames, ignore_index=True), metadata


def normalize_text(series: pd.Series) -> pd.Series:
    """Trim strings and represent known missing tokens as pd.NA, never literal nan."""
    result = series.astype("string").str.strip()
    return result.mask(result.eq("") | result.str.lower().isin(MISSING_TOKENS))


def normalize_identifiers(series: pd.Series) -> pd.Series:
    """Normalize Excel integer representations without removing leading zeros/suffixes."""
    return normalize_text(series).str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and map the eight raw fields to the published contract."""
    validate_raw_schema(frame)
    return frame.rename(columns=COLUMN_MAP)[BASE_COLUMNS].copy()


def normalize_data_types(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize text and parse dates/numbers; invalid values remain missing for audit."""
    result = normalize_columns(frame)
    for col in ("invoice_id", "product_id", "customer_id"):
        result[col] = normalize_identifiers(result[col])
    for col in ("product_name", "country"):
        result[col] = normalize_text(result[col])
    for col in ("quantity", "unit_price"):
        result[col] = pd.to_numeric(normalize_text(result[col]), errors="coerce").astype("float64")
    # Bare Excel serials have ambiguous units: do not silently interpret as nanoseconds.
    dates = result["invoice_date"]
    numeric_dates = dates.map(lambda value: isinstance(value, (int, float, np.number)))
    result["invoice_date"] = pd.to_datetime(dates.mask(numeric_dates), errors="coerce", format="mixed")
    if isinstance(result["invoice_date"].dtype, pd.DatetimeTZDtype):
        raise ValueError("Timezone-aware dates are outside the naive source contract")
    result["invoice_date"] = result["invoice_date"].astype("datetime64[ns]")
    return result


def identifier_masks(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Define structural validity; unusual printable product codes are retained."""
    invoice = frame.invoice_id.str.fullmatch(r"[A-Za-z]*[0-9]+", na=False)
    product = (frame.product_id.notna()
               & ~frame.product_id.str.contains(r"[\x00-\x1f\x7f]", regex=True, na=False)
               & ~frame.product_id.str.fullmatch(r"(?i)[+-]?(?:inf(?:inity)?|[0-9]+\.[0-9]+)", na=False))
    customer = frame.customer_id.str.fullmatch(r"[0-9]+", na=False)
    return invoice, product, customer


def return_candidates(frame: pd.DataFrame) -> pd.Series:
    """A cancellation prefix (case insensitive) OR negative quantity marks an event."""
    return frame.invoice_id.str.upper().str.startswith("C", na=False) | frame.quantity.lt(0)


def describe_numeric(series: pd.Series) -> dict[str, Any]:
    """Finite descriptive statistics, including tails, suitable for strict JSON."""
    values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return {"count": 0}
    description = values.describe(percentiles=[.25, .5, .75, .9, .95, .99]).to_dict()
    q1, q3 = values.quantile([.25, .75])
    lower, upper = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    description.update({"iqr_lower": float(lower), "iqr_upper": float(upper),
                        "outside_1_5_iqr": int(((values < lower) | (values > upper)).sum()),
                        "top_5": values.nlargest(5).tolist()})
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
            for k, v in description.items()}


def inspect_special_product_codes(frame: pd.DataFrame) -> dict[str, Any]:
    """Inspect actual names/counts/values; exclude listed codes only with name evidence."""
    unusual = ~frame.product_id.str.fullmatch(r"[0-9]{5}[A-Za-z]*", na=False)
    selected = frame[unusual | frame.product_id.isin(NON_MERCHANDISE)].copy()
    selected["value"] = (selected.quantity * selected.unit_price).replace([np.inf, -np.inf], np.nan)
    records, confirmed = [], []
    for code, group in selected.groupby("product_id", dropna=True, sort=True):
        names = sorted(group.product_name.dropna().unique().tolist())
        evidence = code in NON_MERCHANDISE and bool(
            group.product_name.str.contains(NON_MERCHANDISE.get(code, r"(?!)"),
                                            case=False, regex=True, na=False).any())
        if evidence:
            confirmed.append(code)
        records.append({"product_id": code, "names": names, "rows": len(group),
                        "signed_amount_gbp": float(group.value.sum()),
                        "confirmed_non_merchandise": evidence,
                        "reason": "Explicit code plus observed description evidence" if evidence
                        else "Unclassified: retained for group review"})
    return {"confirmed_codes": confirmed, "observed_unusual_codes": records,
            "codes_with_letters_rows": int(frame.product_id.str.contains(r"[A-Za-z]", na=False).sum()),
            "codes_with_special_characters_rows": int(
                frame.product_id.str.contains(r"[^A-Za-z0-9]", na=False).sum())}


def profile_raw_data(raw: pd.DataFrame, sheets: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure raw issues independently (overlapping counts are intentional)."""
    frame = normalize_data_types(raw)
    missing = {}
    for col in raw.columns:
        text = raw[col].astype("string")
        blank = text.str.strip().eq("").fillna(False)
        tokens = text.str.strip().str.lower().isin(MISSING_TOKENS)
        count = int((raw[col].isna() | blank | tokens).sum())
        missing[col] = {"count": count, "rate": count / len(raw) if len(raw) else 0.,
                        "native_nulls": int(raw[col].isna().sum()),
                        "empty_or_whitespace": int(blank.sum()),
                        "nonstandard_tokens": text[tokens].value_counts().to_dict()}
    invoice_ok, product_ok, customer_ok = identifier_masks(frame)
    q, p = frame.quantity, frame.unit_price
    cancelled = frame.invoice_id.str.upper().str.startswith("C", na=False)
    consistency = {}
    for key, value, label in [
        ("product_id", "product_name", "product_multiple_names"),
        ("invoice_id", "customer_id", "invoice_multiple_customers"),
        ("invoice_id", "invoice_date", "invoice_multiple_times"),
        ("customer_id", "country", "customer_multiple_countries"),
    ]:
        counts = frame.groupby(key)[value].nunique()
        conflicts = counts[counts > 1]
        keys = conflicts.head(20).index
        examples = frame.loc[frame[key].isin(keys), [key, value]].drop_duplicates().head(100)
        consistency[label] = {"groups": len(conflicts), "examples": records_json(examples)}
    duplicates = int(raw.duplicated().sum())
    return {
        "rows": len(raw), "columns": len(raw.columns), "sheets": sheets,
        "sheet_count": len(sheets), "dtypes": {c: str(t) for c, t in raw.dtypes.items()},
        "memory_bytes": int(raw.memory_usage(deep=True).sum()),
        "date_min": timestamp_json(frame.invoice_date.min()),
        "date_max": timestamp_json(frame.invoice_date.max()),
        "cardinality": {c: int(frame[c].nunique()) for c in STRING_COLUMNS},
        "missing": missing,
        "duplicates": {"total": duplicates, "rate": duplicates / len(raw) if len(raw) else 0,
                       "within_sheets": sum(s["duplicates"] for s in sheets),
                       "cross_sheet_excess": duplicates - sum(s["duplicates"] for s in sheets)},
        "invalid": {
            "quantity_negative": int(q.lt(0).sum()), "quantity_zero": int(q.eq(0).sum()),
            "quantity_missing_or_non_numeric": int(q.isna().sum()),
            "quantity_non_numeric": int((q.isna() & normalize_text(raw.Quantity).notna()).sum()),
            "quantity_non_integer": int((np.isfinite(q) & q.mod(1).ne(0)).sum()),
            "quantity_infinite": int(np.isinf(q).sum()),
            "price_negative": int(p.lt(0).sum()), "price_zero": int(p.eq(0).sum()),
            "price_missing_or_non_numeric": int(p.isna().sum()),
            "price_non_numeric": int((p.isna() & normalize_text(raw.Price).notna()).sum()),
            "price_infinite": int(np.isinf(p).sum()), "invoice_C": int(cancelled.sum()),
            "invalid_invoice": int((~invoice_ok).sum()), "invalid_product": int((~product_ok).sum()),
            "invalid_or_missing_customer": int((~customer_ok).sum()),
            "invalid_date": int(frame.invoice_date.isna().sum()),
            "unusual_invoice_format": int((~frame.invoice_id.str.fullmatch(r"[Cc]?[0-9]{6}", na=False)).sum()),
        },
        "numeric": {"quantity": describe_numeric(q), "unit_price": describe_numeric(p)},
        "consistency": consistency, "special_products": inspect_special_product_codes(frame),
        "positive_purchase_amount_missing_customer_gbp": float(
            (q * p).where(~return_candidates(frame) & q.gt(0) & p.gt(0)
                          & np.isfinite(q * p) & frame.customer_id.isna(), 0).sum()),
    }


def timestamp_json(value: Any) -> str | None:
    """Render a nullable timestamp in ISO format."""
    return None if pd.isna(value) else value.isoformat()


def records_json(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame diagnostics to JSON-native records."""
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def add_audit(log: list[dict[str, Any]], step: str, before: int, after: int,
              reason: str, routed: int = 0) -> None:
    """Append one sequential audit step; rejected counts exclude routed events."""
    log.append({"step": step, "description": step.replace("_", " "),
                "rows_before": before, "rows_after": after,
                "rows_removed": before - after - routed,
                "rows_routed_to_returns": routed, "reason": reason})


def clean_data(raw: pd.DataFrame, confirmed_codes: list[str] | None = None
               ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Partition raw rows into duplicates, rejected, purchases, and signed return events."""
    validate_raw_schema(raw)
    log: list[dict[str, Any]] = []
    unique = raw.drop_duplicates(keep="first")
    raw_duplicates = len(raw) - len(unique)
    add_audit(log, "exact_duplicate_removal", len(raw), len(unique), "All eight original fields; keep first")
    frame = normalize_data_types(unique)
    add_audit(log, "normalize_columns", len(frame), len(frame), "Exact eight-field contract mapping")
    add_audit(log, "normalize_data_types", len(frame), len(frame), "Nullable strings; finite numerics checked later; naive ns dates")
    normalized_duplicate_mask = frame.duplicated(keep="first")
    normalized_duplicates = int(normalized_duplicate_mask.sum())
    duplicate_examples = records_json(frame[normalized_duplicate_mask].head(10))
    before = len(frame)
    frame = frame.loc[~normalized_duplicate_mask].copy()
    add_audit(log, "normalized_duplicate_removal", before, len(frame), "All eight normalized fields; separately audited")
    if confirmed_codes is None:
        confirmed_codes = inspect_special_product_codes(frame)["confirmed_codes"]
    candidates = return_candidates(frame)
    add_audit(log, "classify_return_candidates", len(frame), len(frame),
              f"Before positive-purchase filters: {int(candidates.sum())} C-prefix OR negative-quantity candidates")
    frame["_return"] = candidates
    rejected, lost_amount = {}, {}

    def reject(step: str, invalid: pd.Series, reason: str) -> None:
        nonlocal frame
        invalid = invalid.fillna(True)
        before = len(frame)
        dropped = frame.loc[invalid]
        rejected[step] = len(dropped)
        amount = dropped.quantity * dropped.unit_price
        lost_amount[step] = float(amount.where(np.isfinite(amount), 0).sum())
        frame = frame.loc[~invalid].copy()
        add_audit(log, step, before, len(frame), reason)

    invoice_ok, product_ok, _ = identifier_masks(frame)
    reject("invalid_identifiers", ~invoice_ok | ~product_ok, "Missing/malformed invoice or product ID")
    reject("invalid_dates", frame.invoice_date.isna(), "Unparseable or missing invoice_date")
    numeric_ok = (np.isfinite(frame.quantity) & np.isfinite(frame.unit_price)
                  & frame.quantity.mod(1).eq(0)
                  & frame.quantity.ge(-(2 ** 63)) & frame.quantity.lt(2 ** 63))
    reject("invalid_numeric_values", ~numeric_ok, "Finite price; finite integral int64 quantity, no rounding")
    with np.errstate(over="ignore", invalid="ignore"):
        amounts = frame.quantity * frame.unit_price
    reject("invalid_total_amount", ~np.isfinite(amounts), "Product of quantity and price must be finite")
    returns = frame.loc[frame._return, BASE_COLUMNS].copy()
    before = len(frame)
    frame = frame.loc[~frame._return, BASE_COLUMNS].copy()
    add_audit(log, "route_returns", before, len(frame),
              "Preserve signed quantity, any finite price, nullable customer, and non-merchandise events", len(returns))
    _, _, customer_ok = identifier_masks(frame)
    missing_customer_amount = float((frame.quantity * frame.unit_price).where(
        ~customer_ok & frame.quantity.gt(0) & frame.unit_price.gt(0), 0).sum())
    reject("missing_or_invalid_purchase_customer", ~customer_ok, "No inferred/fabricated customer identifiers")
    reject("non_positive_purchase_quantity", frame.quantity.le(0), "Purchases require quantity > 0")
    reject("non_positive_purchase_price", frame.unit_price.le(0), "Purchases require unit_price > 0")
    excluded = frame.loc[frame.product_id.isin(confirmed_codes)]
    excluded_codes = []
    for code, group in excluded.groupby("product_id", sort=True):
        excluded_codes.append({"product_id": code, "rows": len(group),
                               "amount_gbp": float((group.quantity * group.unit_price).sum())})
    reject("confirmed_non_merchandise", frame.product_id.isin(confirmed_codes),
           "Explicit code list AND description evidence; unknown codes retained")
    transactions = finalize_frame(frame)
    returns = finalize_frame(returns)
    add_audit(log, "compute_total_amount", len(transactions), len(transactions), "quantity * unit_price in GBP; also computed on returns")
    validate_processed_data(transactions)
    validate_processed_data(returns, returns=True)
    if not set(transactions.index).isdisjoint(set(returns.index)):
        raise ValueError("A source row was routed into both outputs")
    duplicates = raw_duplicates + normalized_duplicates
    reconciliation = {"raw_rows": len(raw), "raw_duplicates_removed": raw_duplicates,
                      "normalized_duplicates_removed": normalized_duplicates,
                      "duplicate_rows_removed": duplicates,
                      "rejected_rows": sum(rejected.values()),
                      "purchase_rows": len(transactions), "return_rows": len(returns)}
    reconciliation["balanced"] = len(raw) == duplicates + sum(rejected.values()) + len(transactions) + len(returns)
    if not reconciliation["balanced"]:
        raise ValueError(f"Unbalanced row reconciliation: {reconciliation}")
    add_audit(log, "final_validation", len(transactions), len(transactions), "Contract, row reconciliation, source-row disjointness checked")
    details = {"reconciliation": reconciliation, "rejected_by_step": rejected,
               "rejected_signed_amount_by_step_gbp": lost_amount,
               "normalized_duplicate_examples": duplicate_examples,
               "positive_purchase_amount_removed_missing_or_invalid_customer_gbp": missing_customer_amount,
               "excluded_non_merchandise": excluded_codes,
               "confirmed_exclusion_codes": confirmed_codes,
               "return_anomalies": return_anomalies(returns),
               "purchase_retention_rate": len(transactions) / len(raw) if len(raw) else 0.,
               "combined_retention_rate": (len(transactions) + len(returns)) / len(raw) if len(raw) else 0.}
    return transactions, returns, details, log


def finalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Materialize exact dtypes and deterministic ordering, retaining source index internally."""
    result = frame[BASE_COLUMNS].copy()
    for col in STRING_COLUMNS:
        result[col] = result[col].astype("string")
    result["quantity"] = result.quantity.astype("int64")
    result["unit_price"] = result.unit_price.astype("float64")
    result["invoice_date"] = result.invoice_date.astype("datetime64[ns]")
    result["total_amount"] = (result.quantity * result.unit_price).astype("float64")
    return result[OUTPUT_COLUMNS].sort_values(
        ["invoice_date", "invoice_id", "customer_id", "product_id", "quantity", "unit_price", "product_name", "country"],
        kind="stable", na_position="last")


def return_anomalies(frame: pd.DataFrame) -> dict[str, int]:
    """Quantify atypical return events without interpreting them as settled refunds."""
    cancelled = frame.invoice_id.str.upper().str.startswith("C", na=False)
    return {"C_positive_quantity": int((cancelled & frame.quantity.gt(0)).sum()),
            "C_zero_quantity": int((cancelled & frame.quantity.eq(0)).sum()),
            "non_C_negative_quantity": int((~cancelled & frame.quantity.lt(0)).sum()),
            "zero_price": int(frame.unit_price.eq(0).sum()),
            "negative_price": int(frame.unit_price.lt(0).sum()),
            "missing_customer": int(frame.customer_id.isna().sum())}


def validate_processed_data(frame: pd.DataFrame, returns: bool = False) -> None:
    """Fail on contract violations; same checks apply before and after Parquet export."""
    if list(frame.columns) != OUTPUT_COLUMNS:
        raise ValueError("Processed column names/order do not match the nine-column contract")
    for col in STRING_COLUMNS:
        if not isinstance(frame[col].dtype, pd.StringDtype):
            raise ValueError(f"Expected nullable string for {col}; found {frame[col].dtype}")
    if str(frame.quantity.dtype) != "int64" or str(frame.invoice_date.dtype) != "datetime64[ns]":
        raise ValueError("Expected int64 quantity and datetime64[ns] invoice_date")
    if any(str(frame[col].dtype) != "float64" for col in ("unit_price", "total_amount")):
        raise ValueError("Expected float64 prices and amounts")
    invoice_ok, product_ok, customer_ok = identifier_masks(frame)
    if not (invoice_ok & product_ok & frame.invoice_date.notna()).all():
        raise ValueError("Invalid required event fields")
    if not np.isfinite(frame[["quantity", "unit_price", "total_amount"]].to_numpy()).all():
        raise ValueError("Non-finite output numeric value")
    if not np.allclose(frame.total_amount, frame.quantity * frame.unit_price, rtol=1e-12, atol=1e-8):
        raise ValueError("total_amount does not equal signed quantity * unit_price")
    if frame.duplicated().any():
        raise ValueError("Exact duplicate output rows")
    if returns:
        if not return_candidates(frame).all():
            raise ValueError("Non-return row in return output")
    elif not (customer_ok & frame.quantity.gt(0) & frame.unit_price.gt(0)
              & frame.total_amount.gt(0) & ~return_candidates(frame)).all():
        raise ValueError("Invalid positive purchase")


def frame_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Summarize an output for handover and comparison."""
    return {"rows": len(frame), "columns": len(frame.columns),
            "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
            "cardinality": {c: int(frame[c].nunique()) for c in STRING_COLUMNS},
            "missing": {c: int(frame[c].isna().sum()) for c in frame},
            "duplicates": int(frame.duplicated().sum()),
            "date_min": timestamp_json(frame.invoice_date.min()), "date_max": timestamp_json(frame.invoice_date.max()),
            "memory_bytes": int(frame.memory_usage(deep=True).sum()),
            "total_amount_gbp": float(frame.total_amount.sum()),
            "content_sha256": hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()}


def export_processed_data(frame: pd.DataFrame, path: Path, returns: bool = False) -> dict[str, Any]:
    """Write Snappy Parquet without index; validate exact content/schema on readback."""
    validate_processed_data(frame, returns=returns)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", compression="snappy", index=False)
    restored = pd.read_parquet(path, engine="pyarrow")
    validate_processed_data(restored, returns=returns)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), restored, check_exact=True)
    schema = pq.read_schema(path)
    if not all(pa.types.is_string(schema.field(col).type) or pa.types.is_large_string(schema.field(col).type)
               for col in STRING_COLUMNS):
        raise ValueError("Arrow string schema was not preserved")
    return {"bytes": path.stat().st_size, "MB": path.stat().st_size / 1_000_000,
            "MiB": path.stat().st_size / 1024 ** 2, "arrow_schema": str(schema), "round_trip": True}


def export_sample_data(transactions: pd.DataFrame, returns: pd.DataFrame, output: Path,
                       seed: int = 42, size: int = 100) -> dict[str, Any]:
    """Sample customer IDs deterministically, retaining all their rows in both outputs."""
    customers = np.array(sorted(set(transactions.customer_id.dropna()) | set(returns.customer_id.dropna())))
    selected = sorted(np.random.default_rng(seed).choice(customers, min(size, len(customers)), replace=False).tolist())
    samples = {}
    for name, frame in [("transactions", transactions), ("returns", returns)]:
        sample = frame[frame.customer_id.isin(selected)]
        samples[name] = {"rows": len(sample), **export_processed_data(
            sample, output / "samples" / f"{name}_sample.parquet", returns=name == "returns")}
    return {"method": "Seed 42 choice without replacement from sorted union of identified customers; full history",
            "seed": seed, "customer_count": len(selected), "customer_ids": selected, "files": samples}


def run_pipeline(input_path: Path, output_dir: Path, report_dir: Path) -> dict[str, Any]:
    """Execute one complete read/profile/clean/export pass and prove input immutability."""
    input_path, output_dir, report_dir = map(Path, (input_path, output_dir, report_dir))
    # Guard raw directories against accidental use as an artifact destination.
    raw_directory = input_path.resolve().parent
    for destination in (output_dir, report_dir):
        if destination.resolve() == raw_directory or raw_directory in destination.resolve().parents:
            raise ValueError("Output/report directories must not be inside the raw-data directory")
    before_hash = sha256_file(input_path)
    raw, sheets = load_raw_data(input_path)
    LOGGER.info("Profiling %s raw rows", len(raw))
    profile = profile_raw_data(raw, sheets)
    transactions, returns, cleaning, log = clean_data(raw, profile["special_products"]["confirmed_codes"])
    load_log = []
    for sheet in sheets:
        add_audit(load_log, "load_sheet", sheet["rows"], sheet["rows"], sheet["name"])
    add_audit(load_log, "combine_sheets", len(raw), len(raw), "All expected sheets combined in workbook order")
    log = load_log + log
    LOGGER.info("Exporting %s purchases and %s return events", len(transactions), len(returns))
    files = {"raw": {"bytes": input_path.stat().st_size,
                     "MB": input_path.stat().st_size / 1_000_000,
                     "MiB": input_path.stat().st_size / 1024 ** 2}}
    for name, frame in [("transactions", transactions), ("returns", returns)]:
        files[name] = export_processed_data(frame, output_dir / f"{name}.parquet", returns=name == "returns")
    samples = export_sample_data(transactions, returns, output_dir)
    files["processed_total_bytes"] = files["transactions"]["bytes"] + files["returns"]["bytes"]
    files["processed_to_raw_ratio"] = files["processed_total_bytes"] / files["raw"]["bytes"]
    after_hash = sha256_file(input_path)
    if before_hash != after_hash:
        raise RuntimeError("Raw file checksum changed during execution")
    add_audit(log, "export_parquet", len(transactions), len(transactions), "Both outputs and samples read back; exact frame equality")
    report = {"raw": profile, "cleaning": cleaning,
              "transactions": frame_summary(transactions), "returns": frame_summary(returns),
              "files": files, "samples": samples, "environment": environment_versions(),
              "validation": {"schema": True, "row_reconciliation": True, "source_rows_disjoint": True,
                             "parquet_round_trip": True, "raw_unchanged": True,
                             "raw_sha256_before": before_hash, "raw_sha256_after": after_hash},
              "policy": {"returns_schema": "Same nine columns; customer_id nullable; signed finite price including zero/negative",
                         "duplicates": "Exact eight raw fields, then exact eight normalized fields; keep first",
                         "outliers": "Retained; no scaling, clipping, or winsorizing",
                         "invoice_validity": "Nonempty letters prefix optional + digits; unusual format flagged",
                         "customer_validity": "Purchases: digit string; returns: nullable original normalized ID",
                         "product_validity": "Nonempty printable; reject fractional numeric and infinity tokens",
                         "timezone": "Unspecified naive source time; no conversion",
                         "non_merchandise": "Exclude positive purchases only, explicit codes with observed name evidence"}}
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "data_quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(log).to_csv(report_dir / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    LOGGER.info("Reconciliation: %s", cleaning["reconciliation"])
    return report


def main() -> None:
    """Command-line entry point; defaults are portable and relative to this module."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/raw/online_retail_II.xlsx")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run_pipeline(args.input, args.output_dir, args.report_dir)
    except (OSError, ValueError, RuntimeError) as error:
        LOGGER.error("Pipeline failed: %s", error)
        raise


if __name__ == "__main__":
    main()
