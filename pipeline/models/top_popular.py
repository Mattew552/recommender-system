"""Ранжирование по числу уникальных положительных пользователей."""

from itertools import islice

import numpy as np

from .common import Query, TrainingData


class TopPopular:
    name = "TopPopular"

    def __init__(self, train: TrainingData, counts: np.ndarray | None = None):
        if counts is None:
            counts = train.interactions.getnnz(axis=0)
        self.counts = counts
        order = np.argsort(-counts, kind="stable")
        self.popular = [(int(item), float(counts[item])) for item in order]

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]:
        return [
            list(islice((entry for entry in self.popular if entry[0] not in query.seen), k))
            for query in queries
        ]
