from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.analysis import event_summary
from pipeline.split import WINDOW_MS


class AnalysisTests(TestCase):
    def test_pairs_zero_days_and_non_midnight_boundaries(self):
        end = 1_690_000_000_123
        path = Path(self.enterContext(TemporaryDirectory())) / "events.parquet"
        pl.DataFrame({
            "user_id": ["u", "u", "u", "v", "v"],
            "item_id": ["a", "a", "b", "a", "a"],
            "rating": [3, 5, 5, 4, 5],
            "timestamp": [
                end - 3 * WINDOW_MS - 1, end - 2 * WINDOW_MS - 1,
                end - 2 * WINDOW_MS, end - WINDOW_MS, end - 1,
            ],
        }).write_parquet(path)
        stats = event_summary(path)
        self.assertEqual((stats["users"], stats["items"], stats["pairs"]), (2, 2, 3))
        self.assertEqual(stats["by_rating"], [(3, 1), (4, 1), (5, 3)])
        self.assertEqual(stats["by_year"], [(2023, 5)])
        self.assertEqual(len(stats["daily"]), 42)
        self.assertEqual([i for i, count in enumerate(stats["daily"]) if count], [13, 14, 28, 41])
