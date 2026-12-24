import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import polars as pl

from pipeline.split import month_edges, split
from pipeline.transform import transform

FIRST_TIMESTAMP = 830_908_800_000  # 1996-05-01 UTC
LAST_EXCLUDED_TIMESTAMP = 1_696_118_400_000  # 2023-10-01 UTC


class TransformTests(TestCase):
    def test_normalizes_and_validates_reviews_before_deduplication(self):
        time = FIRST_TIMESTAMP
        base = {"user_id": " u ", "parent_asin": " i ", "rating": 4.0, "timestamp": time}
        reviews = [
            base,
            dict(base, user_id="u", parent_asin="i"),
            dict(base, timestamp=time + 1),
            dict(base, rating=3.0),
            dict(base, user_id="u2"),
            dict(base, parent_asin="i2"),
            dict(base, timestamp=None, sort_timestamp=time + 2, rating=5.0),
        ]
        for invalid_fields in (
            {"user_id": None},
            {"user_id": "   "},
            {"parent_asin": ""},
            {"rating": None},
            {"rating": 0.9},
            {"rating": 5.1},
            {"timestamp": None},
            {"timestamp": time - 1},
            {"timestamp": LAST_EXCLUDED_TIMESTAMP},
        ):
            reviews.append(dict(base, **invalid_fields))

        with TemporaryDirectory() as directory:
            source = Path(directory) / "All_Beauty.json"
            source.write_text("\n".join(map(json.dumps, reviews)) + "\n", encoding="utf-8")
            output = source.with_name("events.parquet")
            quality = transform(source, output)
            events = pl.read_parquet(output)

        self.assertEqual(
            quality,
            {"raw_rows": 16, "removed_invalid": 9, "removed_duplicates": 1, "clean_rows": 6},
        )
        self.assertEqual(
            events.schema,
            pl.Schema(
                {
                    "user_id": pl.String,
                    "item_id": pl.String,
                    "rating": pl.Float32,
                    "timestamp": pl.Int64,
                    "is_positive": pl.Boolean,
                }
            ),
        )
        self.assertCountEqual(
            events.rows(),
            [
                ("u", "i", 4.0, time, True),
                ("u", "i", 4.0, time + 1, True),
                ("u", "i", 3.0, time, False),
                ("u2", "i", 4.0, time, True),
                ("u", "i2", 4.0, time, True),
                ("u", "i", 5.0, time + 2, True),
            ],
        )


class SplitTests(TestCase):
    def test_calendar_boundaries_and_trimmed_tail(self):
        def ms(day):
            return round(datetime.fromisoformat(day + "T12:34:56.789").replace(tzinfo=UTC).timestamp() * 1000)

        last = ms("2023-09-13") - 1
        start, valid, test, end = map(ms, ["2020-04-13", "2022-04-13", "2022-10-13", "2023-04-13"])
        timestamps = [start - 1, start, valid - 1, valid, test - 1, test, end - 1, end, last]
        events = pl.DataFrame({"timestamp": timestamps, "is_positive": True})
        output = Path(self.enterContext(TemporaryDirectory()))
        events.write_parquet(output / "events.parquet")
        cutoffs, stats = split(output / "events.parquet", output)
        self.assertEqual(cutoffs, {"train_start": start, "valid_start": valid, "test_start": test, "end": end})
        self.assertEqual(stats["events"].to_list(), [2, 2, 2])
        for i, name in enumerate(("train", "valid", "test")):
            actual = pl.read_parquet(output / f"{name}.parquet")
            self.assertEqual(actual["timestamp"].to_list(), timestamps[1 + 2*i:3 + 2*i])
        edges = month_edges(ms("2024-08-31") - 1)
        self.assertEqual(edges[-3:], [ms("2024-01-31"), ms("2024-02-29"), ms("2024-03-31")])

    def test_leaves_published_outputs_intact_when_a_split_is_empty(self):
        with TemporaryDirectory() as directory:
            output_dir = Path(directory)
            events_path = output_dir / "events.parquet"
            pl.DataFrame({"timestamp": [FIRST_TIMESTAMP], "is_positive": [True]}).write_parquet(
                events_path
            )
            previous_files = [output_dir / f"{name}.parquet" for name in ("train", "valid", "test")]
            for path in previous_files:
                path.write_bytes(b"previous output")

            with self.assertRaisesRegex(ValueError, "Пустые выборки"):
                split(events_path, output_dir)

            for path in previous_files:
                self.assertEqual(path.read_bytes(), b"previous output")
