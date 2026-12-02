"""Check real TV1 artifacts and update the report with final saved-notebook evidence."""

from __future__ import annotations

import json

import nbformat
import pandas as pd
from PIL import Image

from .eda_report import test_summary, write_report
from .preprocessing import PROJECT_ROOT, frame_summary, sha256_file, validate_processed_data


def main() -> None:
    """Fail on missing, stale or inconsistent outputs; never manufacture PASS results."""
    root = PROJECT_ROOT
    q = json.loads((root / "reports/data_quality.json").read_text(encoding="utf-8"))
    tables = json.loads((root / "reports/eda_tables.json").read_text(encoding="utf-8"))
    repro = json.loads((root / "reports/reproducibility.json").read_text(encoding="utf-8"))
    assert repro["passed"] and repro["raw_unchanged"]
    assert sha256_file(root / "data/raw/online_retail_II.xlsx") == q["validation"]["raw_sha256_before"] == repro["raw_sha256"]
    frames = {}
    for name in ("transactions", "returns"):
        frame = pd.read_parquet(root / f"data/processed/{name}.parquet")
        validate_processed_data(frame, returns=name == "returns")
        summary = frame_summary(frame)
        assert summary["content_sha256"] == q[name]["content_sha256"] == repro["content_sha256"][name]
        assert summary["rows"] == q[name]["rows"]
        assert (root / f"data/processed/{name}.parquet").stat().st_size == q["files"][name]["bytes"]
        frames[name] = frame
        sample = pd.read_parquet(root / f"data/processed/samples/{name}_sample.parquet")
        expected = frame[frame.customer_id.isin(q["samples"]["customer_ids"])].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, sample, check_exact=True)
    r = q["cleaning"]["reconciliation"]
    assert r["raw_rows"] == r["duplicate_rows_removed"] + r["rejected_rows"] + r["purchase_rows"] + r["return_rows"]
    notebook = nbformat.read(root / "notebooks/01_eda.ipynb", as_version=4)
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells and all(cell.execution_count is not None for cell in code_cells)
    errors = [out for cell in code_cells for out in cell.outputs if out.output_type == "error"]
    assert not errors
    image_outputs = sum("image/png" in out.get("data", {}) for cell in code_cells for out in cell.outputs)
    figure_files = tables["notebook_validation"]["figures_created"]
    assert len(figure_files) == 12 and image_outputs >= 12
    for name in figure_files:
        with Image.open(root / "reports/figures" / name) as image:
            assert image.width >= 1000 and image.height >= 500
            image.verify()
    assert tables["notebook_validation"]["processed_matches_quality_json"]
    assert sum(row["orders"] for row in tables["monthly"]) == tables["invoice_consistency"]["order_count"]
    tests = test_summary(root)
    assert tests.get("passed", 0) > 0 and tests["failed"] == 0 and tests["skipped"] == 0
    result = {"passed": True, "unit_tests": tests, "schema": True, "row_reconciliation": True,
              "parquet_round_trip": q["validation"]["parquet_round_trip"],
              "sample_full_customer_history": True, "raw_unchanged": True,
              "reproducibility": True, "notebook_executed": True,
              "notebook_code_cells": len(code_cells), "notebook_error_outputs": len(errors),
              "notebook_image_outputs": image_outputs, "png_figures": len(figure_files),
              "notebook_sha256": sha256_file(root / "notebooks/01_eda.ipynb"),
              "content_sha256": {name: q[name]["content_sha256"] for name in frames}}
    (root / "reports/delivery_validation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    cleaning_log = pd.read_csv(root / "reports/cleaning_log.csv")
    write_report(root, frames["transactions"], frames["returns"], q, cleaning_log, tables)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
