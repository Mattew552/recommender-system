"""Обучающие индексы и единый контракт генераторов."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix


@dataclass
class TrainingData:
    user_index: dict[str, int]
    item_index: dict[str, int]
    item_ids: list[str]
    interactions: csr_matrix


def load_training(core_path: Path) -> TrainingData:
    pairs = pl.read_parquet(core_path)
    users = pairs.select("user_id").unique().sort("user_id").with_row_index("user_index")
    items = pairs.select("item_id").unique().sort("item_id").with_row_index("item_index")
    encoded = pairs.join(users, on="user_id").join(items, on="item_id")
    interactions = csr_matrix(
        (
            np.ones(encoded.height, dtype=np.float32),
            (encoded["user_index"].to_numpy(), encoded["item_index"].to_numpy()),
        ),
        shape=(users.height, items.height),
    )
    return TrainingData(
        dict(users.select("user_id", "user_index").iter_rows()),
        dict(items.select("item_id", "item_index").iter_rows()),
        items["item_id"].to_list(),
        interactions,
    )


@dataclass
class Query:
    user_index: int | None
    seen: set[int]
    positive: set[int] = field(default_factory=set)


class Generator(Protocol):
    name: str

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]: ...


Recommendations = dict[str, list[tuple[str, float]]]


def recommend(
    model: Generator, train: TrainingData, histories: dict[str, set[str]], k: int,
    profiles: dict[str, set[int]] | None = None,
) -> Recommendations:
    profiles = profiles or {}
    queries = [
        Query(
            train.user_index.get(user),
            {train.item_index[item] for item in history if item in train.item_index},
            profiles.get(user, set()),
        )
        for user, history in histories.items()
    ]
    results = model.rank(queries, k)
    return {
        user: [(train.item_ids[item], float(score)) for item, score in ranking]
        for user, ranking in zip(histories, results, strict=True)
    }


def recommendation_frame(model: str, results: Recommendations) -> pl.DataFrame:
    return pl.DataFrame(
        (
            (user, item, model, rank, score)
            for user, ranking in results.items()
            for rank, (item, score) in enumerate(ranking, start=1)
        ),
        schema={
            "user_id": pl.String, "item_id": pl.String, "model": pl.String,
            "rank": pl.UInt32, "score": pl.Float64,
        },
        orient="row",
    )
