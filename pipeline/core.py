"""Однократный отбор по частотам отзывов в train и построение бинарной матрицы."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

PAIR_COLUMNS = ["user_id", "item_id"]


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def counts(frame: pl.DataFrame) -> dict[str, int]:
    users, items = frame.select(pl.col(*PAIR_COLUMNS).n_unique()).row(0)
    return {"users": users, "items": items, "rows": frame.height}


def known_ids(frame: pl.DataFrame, users, items) -> pl.DataFrame:
    """Проверяем принадлежность ID по отдельности, чтобы сохранить новые пары."""
    return frame.filter(
        pl.col("user_id").is_in(pl.Series("users", users, dtype=pl.String).implode()),
        pl.col("item_id").is_in(pl.Series("items", items, dtype=pl.String).implode()),
    )


def build_core(train_path: Path, output_dir: Path, n: int) -> dict:
    if n < 1:
        raise ValueError("n должно быть положительным")
    train_hash = file_hash(train_path)
    train = pl.read_parquet(train_path, columns=[*PAIR_COLUMNS, "is_positive"])
    # Оба порога считаем на одном полном train, включая повторные и низкие оценки.
    users, items = [
        train.group_by(key).len().filter(pl.col("len") >= n)[key]
        for key in PAIR_COLUMNS
    ]
    joined = known_ids(train, users, items)
    positives = joined.filter(pl.col("is_positive"))
    core = positives.select(PAIR_COLUMNS).unique()
    after = counts(core)
    after["pairs"] = after.pop("rows")
    status = "empty" if not after["pairs"] else "ok"
    if status == "ok" and (min(after["users"], after["items"]) < 100 or after["pairs"] < 1000):
        status = "small"

    report = {
        "n": n,
        "filter": "single_pass_all_reviews",
        "before": counts(train),
        "eligible_ids": {"users": len(users), "items": len(items)},
        "joined": counts(joined),
        "positive": counts(positives),
        "after": after,
        "status": status,
        "train_sha256": train_hash,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        core_path = Path(temporary) / "train_core.parquet"
        metadata = Path(temporary) / "core.json"
        core.sort(PAIR_COLUMNS).write_parquet(core_path)
        report["core_sha256"] = file_hash(core_path)
        metadata.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        core_path.replace(output_dir / core_path.name)
        metadata.replace(output_dir / metadata.name)

    return report
