"""Rerun the complete pipeline and compare real contents, schemas and quality metrics."""

import json

import pandas as pd

from .preprocessing import PROJECT_ROOT, run_pipeline, sha256_file


def main() -> None:
    """Compare an existing full run with a fresh full run, including raw checksums."""
    root = PROJECT_ROOT
    report_path = root / "reports/data_quality.json"
    if not report_path.is_file():
        raise FileNotFoundError("Run preprocessing before reproducibility verification")
    first = json.loads(report_path.read_text(encoding="utf-8"))
    frames = {name: pd.read_parquet(root / f"data/processed/{name}.parquet")
              for name in ("transactions", "returns")}
    raw_hash = sha256_file(root / "data/raw/online_retail_II.xlsx")
    second = run_pipeline(root / "data/raw/online_retail_II.xlsx", root / "data/processed", root / "reports")
    if first != second:
        differences = [key for key in first if first[key] != second.get(key)]
        raise AssertionError(f"Quality metrics differ between runs: {differences}")
    for name, frame in frames.items():
        restored = pd.read_parquet(root / f"data/processed/{name}.parquet")
        pd.testing.assert_frame_equal(frame, restored, check_exact=True)
    assert raw_hash == sha256_file(root / "data/raw/online_retail_II.xlsx")
    result = {"passed": True, "complete_pipeline_runs_compared": 2,
              "exact_frame_equality": True, "schema_equality": True,
              "quality_report_equality": True, "raw_unchanged": True,
              "raw_sha256": raw_hash,
              "content_sha256": {name: second[name]["content_sha256"] for name in frames}}
    (root / "reports/reproducibility.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
