"""Database loading and referential integrity tests across all 8 SQLite DBs."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data_loader import DatasetStore


def test_all_sqlite_tables_and_integrity() -> None:
    store = DatasetStore()
    report = store.verify_integrity()

    expected_counts = {
        "ads": 221,
        "case_scopes": 1239,
        "ad_limits": 792,
        "delivery_report": 2155,
        "outcome_reports": 4571,
        "secondary_reports": 2193,
        "ab_tests": 210,
        "video_segment_metrics": 594,
    }
    assert report.tables_loaded == expected_counts
    assert report.briefs_loaded == 30
    assert report.sample_requests_loaded == 37
    assert report.scored_requests_loaded == 500
    assert report.media_files_referenced == 88
    assert report.media_files_on_disk == 88
    assert report.is_healthy, f"Integrity check failed: {report.model_dump()}"


def test_carousel_media_splitting() -> None:
    store = DatasetStore()
    multiline_ads = [ad for ad in store.ads_by_id.values() if len(ad.media_files) > 1]
    assert len(multiline_ads) == 6
    for ad in multiline_ads:
        for rel_path in ad.media_files:
            assert (store.config.dataset_dir / rel_path).is_file()
