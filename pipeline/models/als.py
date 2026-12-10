"""Батчевый implicit ALS на бинарной CSR-матрице."""

from dataclasses import dataclass
from itertools import batched

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from .common import Query, TrainingData


@dataclass(frozen=True)
class ALSParams:
    factors: int = 32
    regularization: float = 0.1
    iterations: int = 10
    seed: int = 42


class ALS:
    name = "ALS"

    def __init__(self, train: TrainingData, params: ALSParams, threads: int, batch_size: int):
        self.batch_size = batch_size
        self.item_count = train.interactions.shape[1]
        self.model = None
        with threadpool_limits(limits=1, user_api="blas"):
            if self.item_count:
                self.model = AlternatingLeastSquares(
                    factors=params.factors,
                    regularization=params.regularization,
                    iterations=params.iterations,
                    random_state=params.seed,
                    num_threads=threads,
                )
                self.model.fit(train.interactions, show_progress=False)

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]:
        output: list[list[tuple[int, float]]] = [[] for _ in queries]
        if self.model is None:
            return output

        eligible = (
            (idx, query) for idx, query in enumerate(queries)
            if query.user_index is not None and len(query.seen) < self.item_count
        )
        with threadpool_limits(limits=1, user_api="blas"):
            for batch in batched(eligible, self.batch_size):
                indexes, users = zip(*batch)
                user_ids = np.array([user.user_index for user in users], dtype=np.int32)
                # Факторы берутся из train_core, маска содержит всю исходную историю.
                indptr = np.cumsum([0, *(len(user.seen) for user in users)], dtype=np.int32)
                mask_ids = np.fromiter(
                    (item for user in users for item in sorted(user.seen)),
                    dtype=np.int32,
                    count=int(indptr[-1]),
                )
                mask = csr_matrix(
                    (np.ones(len(mask_ids), dtype=np.float32), mask_ids, indptr),
                    shape=(len(users), self.item_count),
                )
                ids, scores = self.model.recommend(user_ids, mask, N=min(k, self.item_count))
                for idx, user, items, values in zip(indexes, users, ids, scores, strict=True):
                    ranking = [
                        (int(item), float(score))
                        for item, score in zip(items, values, strict=True)
                        if 0 <= item < self.item_count and item not in user.seen
                    ]
                    output[idx] = sorted(ranking, key=lambda entry: (-entry[1], entry[0]))
        return output
