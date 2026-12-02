"""Intentional small fixtures: never write into real processed data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    COLUMN_MAP, OUTPUT_COLUMNS, SHEETS, clean_data, export_processed_data,
    export_sample_data, identifier_masks, load_raw_data, normalize_columns,
    normalize_data_types, normalize_identifiers, profile_raw_data,
    run_pipeline, validate_processed_data, validate_raw_schema,
)


def make_raw(**changes: object) -> pd.DataFrame:
    """Create one valid raw line item; overrides address one rule at a time."""
    values = dict(Invoice=500001, StockCode="85123A", Description="Product",
                  Quantity=2, InvoiceDate=pd.Timestamp("2010-01-02 09:12:34"),
                  Price=2.55, Country="United Kingdom")
    values["Customer ID"] = 13085.0
    values.update(changes)
    return pd.DataFrame([values])[list(COLUMN_MAP)]


def test_valid_raw_schema():
    validate_raw_schema(make_raw())


@pytest.mark.parametrize("kind", ["missing", "extra", "duplicate"])
def test_bad_raw_schema(kind):
    raw = make_raw()
    if kind == "missing":
        raw = raw.drop(columns="Price")
    elif kind == "extra":
        raw["Surprise"] = 1
    else:
        raw = pd.concat([raw, raw[["Price"]]], axis=1)
    with pytest.raises(ValueError, match="schema"):
        validate_raw_schema(raw)


def test_column_mapping_and_order():
    assert list(normalize_columns(make_raw())) == OUTPUT_COLUMNS[:-1]


def test_identifier_normalization():
    result = normalize_identifiers(pd.Series([13085., " 500001.0 ", "00123", "85123A", "c500002", None, np.nan, "None", " "]))
    assert result.iloc[:5].tolist() == ["13085", "500001", "00123", "85123A", "c500002"]
    assert result.iloc[5:].isna().all()
    assert isinstance(result.dtype, pd.StringDtype)


def test_customer_string_and_datetime_precision():
    tx, _, _, _ = clean_data(make_raw())
    assert tx.customer_id.iloc[0] == "13085"
    assert tx.invoice_date.iloc[0] == pd.Timestamp("2010-01-02 09:12:34")


def test_exact_duplicates_only():
    first = make_raw()
    raw = pd.concat([first, first, make_raw(StockCode="79323P"), make_raw(Quantity=3)], ignore_index=True)
    tx, _, detail, _ = clean_data(raw)
    assert len(tx) == 3
    assert detail["reconciliation"]["raw_duplicates_removed"] == 1


def test_normalization_duplicates_logged_separately():
    raw = pd.concat([make_raw(Invoice="500001"), make_raw(Invoice=" 500001.0 ")], ignore_index=True)
    tx, _, detail, _ = clean_data(raw)
    assert len(tx) == 1
    assert detail["reconciliation"]["normalized_duplicates_removed"] == 1
    assert detail["normalized_duplicate_examples"]


@pytest.mark.parametrize("invoice,quantity", [("C500002", -2), ("c500002", 2), ("500002", -2), ("C500002", 0)])
def test_return_routing_and_signed_values(invoice, quantity):
    tx, ret, detail, _ = clean_data(make_raw(Invoice=invoice, Quantity=quantity))
    assert tx.empty and len(ret) == 1
    assert ret.invoice_id.iloc[0] == invoice
    assert ret.quantity.iloc[0] == quantity
    assert ret.total_amount.iloc[0] == quantity * 2.55
    assert detail["reconciliation"]["balanced"]


@pytest.mark.parametrize("price", [0., -1.5])
def test_returns_keep_nonpositive_price(price):
    _, ret, _, _ = clean_data(make_raw(Invoice="C500002", Quantity=-2, Price=price))
    assert ret.unit_price.iloc[0] == price


@pytest.mark.parametrize("changes", [
    {"Quantity": 0}, {"Price": 0}, {"Price": -1}, {"Quantity": 1.25},
    {"Quantity": np.nan}, {"Quantity": np.inf}, {"Price": np.inf},
    {"Price": -np.inf}, {"Price": "wrong"}, {"InvoiceDate": "wrong"},
    {"InvoiceDate": 41000}, {"Customer ID": None}, {"Customer ID": "13085.5"},
    {"Invoice": None}, {"Invoice": "???"}, {"StockCode": None},
    {"StockCode": "123.5"}, {"StockCode": "inf"}, {"Quantity": float(2 ** 63)},
    {"Quantity": 2, "Price": 1.7e308},
])
def test_invalid_purchase_rejected(changes):
    tx, ret, detail, _ = clean_data(make_raw(**changes))
    assert tx.empty and ret.empty
    assert detail["reconciliation"]["rejected_rows"] == 1
    assert detail["reconciliation"]["balanced"]


def test_missing_return_customer_is_real_null():
    _, ret, detail, _ = clean_data(make_raw(Invoice="C500002", **{"Customer ID": np.nan}))
    assert pd.isna(ret.customer_id.iloc[0])
    assert detail["return_anomalies"]["missing_customer"] == 1


def test_missing_description_and_country_preserved():
    tx, _, _, _ = clean_data(make_raw(Description=" ", Country=None))
    assert len(tx) == 1 and tx.product_name.isna().all() and tx.country.isna().all()


def test_large_valid_purchase_is_not_clipped():
    tx, _, _, _ = clean_data(make_raw(Quantity=80000, Price=1000))
    assert tx.quantity.iloc[0] == 80000 and tx.total_amount.iloc[0] == 80000000


def test_special_code_requires_evidence_and_keeps_returns():
    raw = pd.concat([
        make_raw(StockCode="POST", Description="POSTAGE"),
        make_raw(Invoice="C500002", StockCode="POST", Description="POSTAGE", Quantity=-1),
        make_raw(StockCode="79323P"), make_raw(StockCode="UNKNOWN", Description="Unclassified"),
    ], ignore_index=True)
    tx, ret, detail, _ = clean_data(raw)
    assert set(tx.product_id) == {"79323P", "UNKNOWN"}
    assert ret.product_id.tolist() == ["POST"]
    assert detail["excluded_non_merchandise"][0]["rows"] == 1
    unknown_post, _, _, _ = clean_data(make_raw(StockCode="POST", Description="Unclassified"))
    assert len(unknown_post) == 1


def test_total_amount_and_contract():
    tx, _, _, _ = clean_data(make_raw())
    validate_processed_data(tx)
    assert list(tx) == OUTPUT_COLUMNS
    assert np.isclose(tx.total_amount.iloc[0], 5.1)
    with pytest.raises(ValueError):
        validate_processed_data(tx.assign(quantity=0))
    with pytest.raises(ValueError):
        validate_processed_data(tx[OUTPUT_COLUMNS[::-1]])


@pytest.mark.parametrize("code,name", [("AMAZONFEE", "AMAZON FEE"), ("m", "Manual"),
                                       ("gift_0001_10", "Dotcomgiftshop Gift Voucher £10.00")])
def test_observed_additional_non_merchandise_codes(code, name):
    tx, _, detail, _ = clean_data(make_raw(StockCode=code, Description=name))
    assert tx.empty
    assert detail["excluded_non_merchandise"][0]["product_id"] == code


def test_pad_merchandise_and_unknown_voucher_preserved():
    raw = pd.concat([make_raw(StockCode="PADS", Description="PADS TO MATCH ALL CUSHIONS"),
                     make_raw(StockCode="gift_0001_60", Description=None)], ignore_index=True)
    tx, _, _, _ = clean_data(raw)
    assert set(tx.product_id) == {"PADS", "gift_0001_60"}


def test_source_partition_and_overlapping_rejections():
    raw = pd.concat([make_raw(), make_raw(), make_raw(Invoice="C500002", Quantity=-2),
                     make_raw(Invoice="bad", Price=0, **{"Customer ID": None})], ignore_index=True)
    tx, ret, detail, log = clean_data(raw)
    assert set(tx.index).isdisjoint(set(ret.index))
    r = detail["reconciliation"]
    assert [r[k] for k in ("raw_rows", "duplicate_rows_removed", "rejected_rows", "purchase_rows", "return_rows")] == [4, 1, 1, 1, 1]
    assert sum(step["rows_removed"] for step in log) == 2


def test_raw_profile_missing_and_consistency():
    raw = pd.concat([make_raw(), make_raw(Description="Other", Country="France"),
                     make_raw(**{"Customer ID": "nan"})], ignore_index=True)
    profile = profile_raw_data(raw, [{"duplicates": 0}])
    assert profile["missing"]["Customer ID"]["count"] == 1
    assert profile["missing"]["Customer ID"]["nonstandard_tokens"] == {"nan": 1}
    assert profile["consistency"]["product_multiple_names"]["groups"] == 1
    assert profile["consistency"]["customer_multiple_countries"]["groups"] == 1


def test_parquet_round_trip(tmp_path):
    tx, ret, _, _ = clean_data(pd.concat([
        make_raw(), make_raw(Invoice="C500002", Quantity=-2, **{"Customer ID": None})], ignore_index=True))
    for name, frame in [("transactions", tx), ("returns", ret)]:
        details = export_processed_data(frame, tmp_path / f"{name}.parquet", returns=name == "returns")
        assert details["round_trip"] and details["bytes"] > 0


def test_samples_keep_whole_customer_history(tmp_path):
    raw = pd.concat([make_raw(Invoice=str(500001 + i), **{"Customer ID": 13000 + i % 3})
                     for i in range(9)], ignore_index=True)
    tx, ret, _, _ = clean_data(raw)
    details = export_sample_data(tx, ret, tmp_path, size=2)
    sample = pd.read_parquet(tmp_path / "samples/transactions_sample.parquet")
    assert len(sample) == 6
    assert set(sample.customer_id) == set(details["customer_ids"])


def test_empty_frame_has_valid_output_schema():
    tx, ret, detail, _ = clean_data(make_raw().iloc[:0])
    validate_processed_data(tx)
    validate_processed_data(ret, returns=True)
    assert tx.empty and ret.empty and detail["reconciliation"]["balanced"]


def test_missing_corrupt_or_unexpected_workbook(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "missing.xlsx")
    path = tmp_path / "bad.xlsx"
    path.write_text("not a workbook")
    with pytest.raises((ValueError, OSError, __import__("zipfile").BadZipFile)):
        load_raw_data(path)
    with pd.ExcelWriter(path) as writer:
        make_raw().to_excel(writer, sheet_name="Unexpected", index=False)
    with pytest.raises(ValueError, match="sheets"):
        load_raw_data(path)


def test_small_workbook_full_pipeline_and_reproducibility(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    source = raw_dir / "input.xlsx"
    with pd.ExcelWriter(source) as writer:
        make_raw().to_excel(writer, sheet_name=SHEETS[0], index=False)
        make_raw(Invoice="C500002", Quantity=-1).to_excel(writer, sheet_name=SHEETS[1], index=False)
    first = run_pipeline(source, tmp_path / "processed", tmp_path / "reports")
    second = run_pipeline(source, tmp_path / "processed", tmp_path / "reports")
    assert first == second
    assert first["validation"]["raw_unchanged"]
    with pytest.raises(ValueError, match="raw-data"):
        run_pipeline(source, raw_dir, tmp_path / "reports")
