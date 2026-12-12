"""Хронологическое разбиение очищенных событий внутри категории."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

WINDOW_MS = 14 * 86_400_000
SPLIT_NAMES = ("train", "valid", "test")


def split_cutoffs(last_timestamp: int) -> dict[str, int]:
    """Границы окон в миллисекундах UTC, правая граница исключается."""
    end = last_timestamp + 1
    return {"valid_start": end - 2 * WINDOW_MS, "test_start": end - WINDOW_MS, "end": end}


def split(events_path: Path, output_dir: Path) -> tuple[dict[str, int], pl.DataFrame]:
    """Записать три выборки после проверки и вернуть границы и статистику."""
    events = pl.scan_parquet(events_path)
    timestamp = pl.col("timestamp")
    total, last_timestamp = events.select(pl.len(), timestamp.max()).collect().row(0)
    if last_timestamp is None:
        raise ValueError(f"Нет событий с timestamp в {events_path}")

    cutoffs = split_cutoffs(last_timestamp)
    valid_start, test_start, end = cutoffs["valid_start"], cutoffs["test_start"], cutoffs["end"]
    conditions = {
        "train": timestamp < valid_start,
        "valid": timestamp.is_between(valid_start, test_start, closed="left"),
        "test": timestamp.is_between(test_start, end, closed="left"),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temp_dir:
        work = Path(temp_dir)
        stats = []
        for name, condition in conditions.items():
            staged = work / f"{name}.parquet"
            events.filter(condition).sink_parquet(staged, engine="streaming")
            stats.append(
                pl.scan_parquet(staged)
                .select(
                    pl.lit(name).alias("split"),
                    pl.len().alias("events"),
                    pl.col("is_positive").sum().alias("positives"),
                    timestamp.min().alias("min_timestamp"),
                    timestamp.max().alias("max_timestamp"),
                )
                .collect(engine="streaming")
            )

        summary = pl.concat(stats)
        empty = summary.filter(pl.col("events") == 0)["split"].to_list()
        if empty:
            raise ValueError(f"Пустые выборки в {events_path}: {', '.join(empty)}")
        if summary["events"].sum() != total:
            raise RuntimeError(f"Сумма размеров выборок не совпадает с {total}")
        if any(
            previous_max >= next_min
            for previous_max, next_min in zip(
                summary["max_timestamp"][:-1], summary["min_timestamp"][1:]
            )
        ):
            raise RuntimeError("Временные диапазоны выборок пересекаются")

        for name in SPLIT_NAMES:
            staged = work / f"{name}.parquet"
            staged.replace(output_dir / staged.name)

    return cutoffs, summary
