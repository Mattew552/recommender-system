"""Батчевый implicit ALS с восстановлением профилей за пределами ядра."""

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
    alpha: float = 1.0


def binary_rows(rows: list[set[int]], columns: int) -> csr_matrix:
    indptr = np.cumsum([0, *(len(row) for row in rows)], dtype=np.int32)
    ids = np.fromiter((i for row in rows for i in sorted(row)), dtype=np.int32, count=int(indptr[-1]))
    return csr_matrix((np.ones(len(ids), dtype=np.float32), ids, indptr), shape=(len(rows), columns))


def top_items(scores: np.ndarray, seen: set[int], k: int) -> list[tuple[int, float]]:
    """Выбрать до K новых товаров. При равных оценках первым идёт меньший ID."""
    k = min(k, len(scores) - len(seen))
    if k <= 0:
        return []
    scores[list(seen)] = -np.inf
    # Сначала определяем порог, затем разрешаем ничьи до усечения списка.
    cutoff = np.partition(scores, -k)[-k]
    better = np.flatnonzero(scores > cutoff)
    tied = np.flatnonzero(scores == cutoff)[: k - len(better)]
    ids = np.concatenate((better, tied))
    order = np.lexsort((ids, -scores[ids]))
    return [(int(item), float(scores[item])) for item in ids[order]]


class ALS:
    name = "ALS"

    def __init__(
        self, train: TrainingData, params: ALSParams, threads: int, batch_size: int,
        *, factors: tuple[np.ndarray, np.ndarray] | None = None, callback=None,
    ):
        self.batch_size = batch_size
        self.item_count = train.interactions.shape[1]
        self.model = AlternatingLeastSquares(
            factors=params.factors, regularization=params.regularization, alpha=params.alpha,
            iterations=params.iterations, random_state=params.seed, num_threads=threads,
        )
        if factors is not None:
            self.model.user_factors, self.model.item_factors = factors
        elif self.item_count:
            with threadpool_limits(limits=1, user_api="blas"):
                def report(epoch, *_):
                    # Отдельная оболочка без кеша YᵀY от предыдущей итерации.
                    snapshot = ALS(
                        train, params, threads, batch_size,
                        factors=(self.model.user_factors, self.model.item_factors),
                    )
                    callback(snapshot, epoch + 1)

                self.model.fit(
                    train.interactions, show_progress=False, callback=report if callback else None
                )

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]:
        output: list[list[tuple[int, float]]] = [[] for _ in queries]
        eligible = (
            (idx, query) for idx, query in enumerate(queries)
            if (query.user_index is not None or query.positive) and len(query.seen) < self.item_count
        )
        with threadpool_limits(limits=1, user_api="blas"):
            for batch in batched(eligible, self.batch_size):
                indexes, users = zip(*batch)
                # Для fold-in важны только положительные пары. Маска исключает все оценки.
                vectors = np.empty((len(users), self.model.factors), dtype=np.float32)
                missing = []
                for i, user in enumerate(users):
                    if user.user_index is None:
                        missing.append(i)
                    else:
                        vectors[i] = self.model.user_factors[user.user_index]
                if missing:
                    likes = binary_rows([users[i].positive for i in missing], self.item_count)
                    vectors[missing] = self.model.recalculate_user(np.arange(len(missing)), likes)
                # В памяти только оценки одного батча, независимо от числа пользователей.
                scores = vectors @ self.model.item_factors.T
                for idx, user, row in zip(indexes, users, scores, strict=True):
                    output[idx] = top_items(row, user.seen, k)
        return output
