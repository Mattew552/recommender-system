"""Хронологическое разбиение очищенных событий внутри категории."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

TRIM_MONTHS = 5
SPLIT_NAMES = ("train", "valid", "test")


def month_edges(last_timestamp: int) -> list[int]:
    """37 границ UTC. Каждую отсчитываем от конца, без накопления сдвигов в феврале."""
    end = pl.from_epoch(pl.lit(last_timestamp + 1), time_unit="ms").dt.offset_by(f"-{TRIM_MONTHS}mo")
    offsets = pl.Series([f"-{months}mo" for months in range(36, -1, -1)])
    return pl.select(end.dt.offset_by(offsets).dt.timestamp("ms")).to_series().to_list()


def split_cutoffs(last_timestamp: int) -> dict[str, int]:
    edges = month_edges(last_timestamp)
    return {"train_start": edges[0], "valid_start": edges[24], "test_start": edges[30], "end": edges[36]}


def split(events_path: Path, output_dir: Path) -> tuple[dict[str, int], pl.DataFrame]:
    """Записать три выборки после проверки и вернуть границы и статистику."""
    events = pl.scan_parquet(events_path)
    timestamp = pl.col("timestamp")
    last_timestamp = events.select(timestamp.max()).collect().item()
    if last_timestamp is None:
        raise ValueError(f"Нет событий с timestamp в {events_path}")

    cutoffs = split_cutoffs(last_timestamp)
    valid_start, test_start, end = cutoffs["valid_start"], cutoffs["test_start"], cutoffs["end"]
    start = cutoffs["train_start"]
    total = events.filter(timestamp.is_between(start, end, closed="left")).select(pl.len()).collect().item()
    conditions = {
        "train": timestamp.is_between(start, valid_start, closed="left"),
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
