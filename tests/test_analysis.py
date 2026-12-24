from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.analysis import event_summary


class AnalysisTests(TestCase):
    def test_pairs_and_ratings_across_all_events(self):
        end = 1_690_000_000_123
        path = Path(self.enterContext(TemporaryDirectory())) / "events.parquet"
        pl.DataFrame({
            "user_id": ["u", "u", "u", "v", "v"],
            "item_id": ["a", "a", "b", "a", "a"],
            "rating": [3, 5, 5, 4, 5],
            "timestamp": [end - i for i in range(5)],
        }).write_parquet(path)
        stats = event_summary(path)
        self.assertEqual((stats["users"], stats["items"], stats["pairs"]), (2, 2, 3))
        self.assertEqual(stats["by_rating"], [(3, 1), (4, 1), (5, 3)])
        self.assertEqual(stats["by_year"], [(2023, 5)])
