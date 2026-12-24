"""Офлайн-оценка рекомендаций новых товаров."""

from dataclasses import dataclass
from math import log2
from pathlib import Path

import polars as pl

from .core import PAIR_COLUMNS, counts, known_ids
from .models.common import Recommendations, TrainingData

Relevance = dict[str, set[str]]


@dataclass
class Evaluation:
    histories: dict[str, set[str]]
    relevant: Relevance
    train_catalog: int
    stages: dict[str, dict[str, int]]


def read_evaluation(
    train_path: Path, window_path: Path, training: TrainingData, train_catalog: int,
) -> Evaluation:
    """Обе стороны цели должны встречаться в положительной матрице train."""
    raw = pl.read_parquet(window_path, columns=[*PAIR_COLUMNS, "is_positive"])
    warm = known_ids(raw, list(training.user_index), training.item_ids)
    positive = warm.filter(pl.col("is_positive"))
    targets = positive.select(PAIR_COLUMNS).unique()

    # Маскируем всё из train, включая оценки 1–3. История не обновляется по valid.
    users = targets["user_id"].unique()
    seen = (
        pl.scan_parquet(train_path)
        .filter(pl.col("user_id").is_in(users.implode()))
        .select(PAIR_COLUMNS)
        .unique()
        .collect(engine="streaming")
    )
    novel = targets.join(seen, on=PAIR_COLUMNS, how="anti").sort(PAIR_COLUMNS)
    relevant: Relevance = {}
    for user, item in novel.iter_rows():
        relevant.setdefault(user, set()).add(item)
    histories = {user: set() for user in relevant}
    for user, item in seen.iter_rows():
        if user in histories:
            histories[user].add(item)
    stages = {
        "raw": counts(raw), "warm": counts(warm), "positive": counts(positive),
        "pairs": counts(targets), "novel": counts(novel),
    }
    return Evaluation(histories, relevant, train_catalog, stages)


def group_metrics(
    relevance: Relevance, results: Recommendations, k: int, discounts: list[float]
) -> dict:
    recall = ndcg = 0.0
    pairs = 0
    for user, relevant in relevance.items():
        hits = 0
        dcg = 0.0
        for position, (item, _) in enumerate(results.get(user, [])[:k]):
            if item in relevant:
                hits += 1
                dcg += discounts[position]

        pairs += len(relevant)
        recall += hits / len(relevant)
        ndcg += dcg / sum(discounts[: min(k, len(relevant))])

    count = len(relevance)
    return {
        "users": count,
        "pairs": pairs,
        "recall": recall / count if count else None,
        "ndcg": ndcg / count if count else None,
    }


def metrics(evaluation: Evaluation, results: Recommendations, k: int) -> dict:
    discounts = [1 / log2(rank + 1) for rank in range(1, k + 1)]
    lengths = [min(k, len(results.get(user, []))) for user in evaluation.relevant]
    unique_items = {
        item for user in evaluation.relevant for item, _ in results.get(user, [])[:k]
    }
    return {
        "k": k,
        "all": group_metrics(evaluation.relevant, results, k, discounts),
        "coverage": len(unique_items) / evaluation.train_catalog if evaluation.train_catalog else None,
        "recommended_items": len(unique_items),
        "train_catalog": evaluation.train_catalog,
        "hit_users": sum(
            any(item in relevant for item, _ in results.get(user, [])[:k])
            for user, relevant in evaluation.relevant.items()
        ),
        "empty_lists": lengths.count(0),
        "short_lists": sum(length < k for length in lengths),
        "mean_list_length": sum(lengths) / len(lengths) if lengths else None,
    }
