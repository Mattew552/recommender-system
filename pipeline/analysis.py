"""Обезличенные сводки по очищенным отзывам для 00_data_analysis.ipynb."""

from pathlib import Path

import polars as pl

from .core import PAIR_COLUMNS
from .split import WINDOW_MS, split_cutoffs

DAY_MS = 86_400_000


def event_summary(events_path: Path) -> dict:
    """Считать каждую пару один раз для разреженности и каждый отзыв для распределений."""
    events = pl.scan_parquet(events_path)
    ts = pl.col("timestamp")
    stats = (
        events.select(
            events=pl.len(),
            first_ms=ts.min(),
            last_ms=ts.max(),
            users=pl.col("user_id").n_unique(),
            items=pl.col("item_id").n_unique(),
        )
        .collect(engine="streaming")
        .row(0, named=True)
    )
    if not stats["events"]:
        raise ValueError(f"Нет событий в {events_path}")

    # Отдельный проход ограничивает пиковую память на Books.
    stats["pairs"] = (
        events.select(PAIR_COLUMNS).unique().select(pl.len()).collect(engine="streaming").item()
    )
    year = pl.from_epoch(ts, time_unit="ms").dt.year()
    stats["by_year"] = events.group_by(year.alias("year")).len().sort("year").collect(engine="streaming").rows()
    stats["by_rating"] = events.group_by("rating").len().sort("rating").collect(engine="streaming").rows()

    # Выравниваем сутки по границе окна, которая может приходиться на середину дня.
    bounds = split_cutoffs(stats["last_ms"])
    start = bounds["valid_start"] - WINDOW_MS
    days = (
        events.filter(ts >= start)
        .group_by(((ts - start) // DAY_MS).alias("day"))
        .len()
        .collect(engine="streaming")
    )
    counts = dict(days.iter_rows())
    stats["daily"] = [counts.get(day, 0) for day in range(3 * WINDOW_MS // DAY_MS)]
    return stats
