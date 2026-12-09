"""Очистка исходных отзывов и запись events.parquet."""

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

POSITIVE_RATING = 4.0
MIN_TS = int(datetime(1996, 5, 1, tzinfo=timezone.utc).timestamp() * 1_000)
MAX_TS = int(datetime(2023, 10, 1, tzinfo=timezone.utc).timestamp() * 1_000)

SOURCE_SCHEMA = {
    "user_id": pl.String,
    "parent_asin": pl.String,
    "rating": pl.Float32,
    "timestamp": pl.Int64,
    "sort_timestamp": pl.Int64,
}
EVENT_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def scan_reviews(source: Path) -> pl.LazyFrame:
    return pl.scan_ndjson(
        source, schema=SOURCE_SCHEMA, ignore_errors=True, low_memory=True
    ).select(
        pl.col("user_id").str.strip_chars().replace("", None),
        pl.col("parent_asin").str.strip_chars().replace("", None).alias("item_id"),
        pl.col("rating"),
        pl.coalesce("timestamp", "sort_timestamp").alias("timestamp"),
    )


def valid_review() -> pl.Expr:
    return (
        pl.col("user_id").is_not_null()
        & pl.col("item_id").is_not_null()
        & pl.col("rating").is_between(1.0, 5.0)
        & pl.col("timestamp").is_between(MIN_TS, MAX_TS, closed="left")
    ).fill_null(False)


def transform(source: Path, events_path: Path) -> dict[str, int]:
    """Очистить отзывы и вернуть числа для контроля качества."""
    reviews = scan_reviews(source)
    is_valid = valid_review()
    raw_rows, valid_rows = (
        reviews.select(pl.len(), is_valid.sum())
        .collect(engine="streaming")
        .row(0)
    )

    if valid_rows == 0:
        raise ValueError(
            f"{source.name}: исходных строк {raw_rows}, некорректных {raw_rows}, "
            "дублей 0, событий 0. После очистки выборка пуста."
        )

    events_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=events_path.parent) as temp_dir:
        staged = Path(temp_dir) / events_path.name
        (
            reviews.filter(is_valid)
            .unique(subset=EVENT_COLUMNS, keep="first", maintain_order=True)
            .with_columns((pl.col("rating") >= POSITIVE_RATING).alias("is_positive"))
            .sink_parquet(staged, engine="streaming")
        )
        clean_rows = pl.scan_parquet(staged).select(pl.len()).collect().item()
        staged.replace(events_path)

    return {
        "raw_rows": raw_rows,
        "removed_invalid": raw_rows - valid_rows,
        "removed_duplicates": valid_rows - clean_rows,
        "clean_rows": clean_rows,
    }
