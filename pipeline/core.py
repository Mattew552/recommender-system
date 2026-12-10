"""Итеративное построение n-core из положительных пар train."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

PAIR_COLUMNS = ["user_id", "item_id"]


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pair_counts(pairs: pl.DataFrame) -> dict[str, int]:
    if pairs.is_empty():
        return {"users": 0, "items": 0, "pairs": 0}
    users, items = pairs.select(pl.col(*PAIR_COLUMNS).n_unique()).row(0)
    return {"users": users, "items": items, "pairs": pairs.height}


def peel_core(pairs: pl.DataFrame, n: int) -> tuple[pl.DataFrame, int]:
    """Удалять обе группы вершин малой степени за один раунд."""
    if n < 1:
        raise ValueError("n должно быть положительным")
    iterations = 0

    while not pairs.is_empty():
        remaining = pairs.filter(
            (pl.len().over("user_id") >= n) & (pl.len().over("item_id") >= n)
        )
        if remaining.height == pairs.height:
            break
        pairs = remaining
        iterations += 1

    return pairs, iterations


def build_core(train_path: Path, output_dir: Path, n: int) -> dict:
    if n < 1:
        raise ValueError("n должно быть положительным")
    train_hash = file_hash(train_path)
    positive_pairs = (
        pl.scan_parquet(train_path)
        .filter(pl.col("is_positive"))
        .select(PAIR_COLUMNS)
        .unique()
        .collect(engine="streaming")
    )
    before = pair_counts(positive_pairs)
    core, iterations = peel_core(positive_pairs, n)
    del positive_pairs
    after = pair_counts(core)
    status = "empty" if not after["pairs"] else "ok"
    if status == "ok" and (min(after["users"], after["items"]) < 100 or after["pairs"] < 1000):
        status = "small"

    report = {
        "n": n,
        "before": before,
        "after": after,
        "iterations": iterations,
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
