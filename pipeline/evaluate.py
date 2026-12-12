"""Офлайн-оценка рекомендаций новых товаров."""

from dataclasses import dataclass, field
from math import log2
from pathlib import Path

import polars as pl

from .core import PAIR_COLUMNS
from .models.common import Recommendations, TrainingData

Relevance = dict[str, set[str]]


@dataclass
class Evaluation:
    histories: dict[str, set[str]]
    relevant: Relevance
    available: Relevance
    train_catalog: int
    profiles: dict[str, set[int]] = field(default_factory=dict)
    positive_users: set[str] = field(default_factory=set)
    positive_items: set[str] = field(default_factory=set)


def read_evaluation(
    train_path: Path, window_path: Path, training: TrainingData, train_catalog: int | None = None,
    *, fold_in: bool = True,
) -> Evaluation:
    targets = (
        pl.scan_parquet(window_path)
        .filter(pl.col("is_positive"))
        .select(PAIR_COLUMNS)
        .unique()
        .collect(engine="streaming")
        .sort(PAIR_COLUMNS)
    )
    users = targets["user_id"].unique()
    histories: dict[str, set[str]] = {user: set() for user in users}
    profiles: dict[str, set[int]] = {}
    positive_users = set()
    if histories:
        train_pairs = (
            pl.scan_parquet(train_path)
            .filter(pl.col("user_id").is_in(users.implode()))
            .select(*PAIR_COLUMNS, "is_positive")
            .unique()
            .collect(engine="streaming")
        )
        for user, item, positive in train_pairs.iter_rows():
            histories[user].add(item)
            if not positive:
                continue
            positive_users.add(user)
            if fold_in and user not in training.user_index and item in training.item_index:
                profiles.setdefault(user, set()).add(training.item_index[item])

    relevant: Relevance = {}
    available: Relevance = {}
    for user, item in targets.iter_rows():
        if item in histories[user]:
            continue
        relevant.setdefault(user, set()).add(item)
        if (user in training.user_index or user in profiles) and item in training.item_index:
            available.setdefault(user, set()).add(item)

    # За один проход по товарам считаем знаменатель Coverage и доступность без n-core.
    item = pl.col("item_id")
    positive_target = pl.col("is_positive") & item.is_in(targets["item_id"].unique().implode())
    catalog, positive_items = (
        pl.scan_parquet(train_path)
        .select(
            item.n_unique() if train_catalog is None else pl.lit(train_catalog),
            item.filter(positive_target).unique().implode().alias("positive_items"),
        )
        .collect(engine="streaming")
        .row(0)
    )
    return Evaluation(
        histories={user: histories[user] for user in relevant},
        relevant=relevant, available=available, train_catalog=catalog,
        profiles={user: items for user, items in profiles.items() if user in relevant},
        positive_users=positive_users.intersection(relevant), positive_items=set(positive_items),
    )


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
        "available": group_metrics(evaluation.available, results, k, discounts),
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
