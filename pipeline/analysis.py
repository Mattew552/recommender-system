"""Обезличенные сводки по очищенным отзывам для 00_data_analysis.ipynb."""

from pathlib import Path

import polars as pl

from .core import PAIR_COLUMNS, counts, known_ids
from .split import SPLIT_NAMES, TRIM_MONTHS, month_edges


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
    return stats


def monthly_counts(frame: pl.DataFrame, edges: list[int]) -> list[int]:
    """Событие на границе принадлежит следующему месяцу. Пустые месяцы сохраняем."""
    month = pl.lit(pl.Series(edges)).search_sorted(pl.col("timestamp"), side="right")
    rows = frame.group_by(month.alias("month")).len()
    totals = dict(rows.iter_rows())
    return [totals.get(i, 0) for i in range(1, len(edges))]


def sample_summary(split: Path, core: Path) -> dict:
    """Сводка для анализа после разбиения. Модели не читают эти данные."""
    source = pl.scan_parquet(split / "events.parquet")
    last = source.select(pl.col("timestamp").max()).collect().item()
    edges = month_edges(last)
    ts = pl.col("timestamp")
    excluded = source.select(
        before=(ts < edges[0]).sum(), tail=(ts >= edges[-1]).sum(), total=pl.len(),
    ).collect().row(0, named=True)
    matrix = pl.read_parquet(core / "train_core.parquet")
    users, items = (matrix[key].unique() for key in PAIR_COLUMNS)
    windows = {}
    monthly = []
    for name, lo, hi in zip(SPLIT_NAMES, (0, 24, 30), (24, 30, 36), strict=True):
        frame = pl.read_parquet(split / f"{name}.parquet")
        if not frame["timestamp"].is_between(edges[lo], edges[hi], closed="left").all():
            raise ValueError(f"{name} не соответствует границам. Повторите split и core.")
        warm = known_ids(frame, users, items)
        windows[name] = {"raw": counts(frame), "warm": counts(warm)}
        monthly.extend(monthly_counts(warm, edges[lo:hi + 1]))
    total = sum(win["raw"]["rows"] for win in windows.values())
    if total + excluded["before"] + excluded["tail"] != excluded["total"]:
        raise ValueError("Разбиение не соответствует events.parquet")
    return {
        "trim_months": TRIM_MONTHS, "before": excluded["before"], "tail": excluded["tail"],
        "edges_ms": edges, "windows": windows, "monthly_reviews": monthly,
    }
