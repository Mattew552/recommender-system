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

    def test_monthly_stats_count_repeats_and_only_trained_ids(self):
        from pipeline.analysis import sample_summary
        from pipeline.core import build_core
        from pipeline.split import month_edges, split

        last = 1_690_000_000_123
        edges = month_edges(last)
        rows = [
            ("u", "a", edges[0] - 1, True),
            ("u", "a", edges[0], True), ("u", "a", edges[0] + 1, False),
            ("v", "b", edges[23], True), ("x", "b", edges[23], False),
            ("u", "b", edges[24], True), ("x", "a", edges[25], True),
            ("u", "unknown", edges[30], True), ("v", "a", edges[35], False),
            ("u", "a", edges[36], True), ("u", "a", last, True),
        ]
        root = Path(self.enterContext(TemporaryDirectory()))
        events = root / "events.parquet"
        pl.DataFrame(rows, schema=["user_id", "item_id", "timestamp", "is_positive"],
                     orient="row").write_parquet(events)
        split(events, root)
        build_core(root / "train.parquet", root / "core", n=1)
        result = sample_summary(root, root / "core")
        self.assertEqual((result["before"], result["tail"]), (1, 2))
        expected = [0] * 36
        expected[0], expected[23], expected[24], expected[35] = 2, 1, 1, 1
        self.assertEqual(result["monthly_reviews"], expected)
        self.assertEqual(result["windows"]["train"]["warm"], {"rows": 3, "users": 2, "items": 2})
