"""ItemKNN с ограниченным графом косинусных соседей."""

from heapq import nsmallest
from itertools import batched

import numpy as np
from implicit.nearest_neighbours import ItemItemRecommender
from scipy.sparse import csr_matrix

from .common import Query, TrainingData

BASE_NEIGHBORS = 64


def cosine_graph(train: TrainingData, neighbors: int, threads: int) -> csr_matrix:
    items = train.interactions.shape[1]
    if not items:
        return csr_matrix((0, 0), dtype=np.float32)
    # Дополнительное место учитывает диагональ, которую пропускает rank.
    model = ItemItemRecommender(K=min(neighbors + 1, items), num_threads=threads)
    inverse_norms = 1.0 / np.sqrt(train.interactions.getnnz(axis=0))
    weighted = train.interactions.multiply(inverse_norms).tocsr()
    model.fit(weighted, show_progress=False)
    return model.similarity


def ordered_row(matrix: csr_matrix, row: int, seed: int, limit: int) -> list[tuple[int, float]]:
    start, stop = matrix.indptr[row : row + 2]
    ids = matrix.indices[start:stop]
    values = matrix.data[start:stop]
    rank = np.lexsort((ids, -values))
    keep = rank[(ids[rank] != seed) & (values[rank] > 0)][:limit]
    return [(int(ids[i]), float(values[i])) for i in keep]


class Neighborhoods:
    """Общий граф и кеш запрошенных строк для разных значений числа соседей."""

    def __init__(self, train: TrainingData, graph: csr_matrix, limit: int):
        self.interactions = train.interactions
        self.graph = graph
        self.limit = limit
        self.rows: dict[int, list[tuple[int, float]]] = {}

    def prepare(self, seeds: set[int]) -> None:
        expand = []
        for seed in seeds.difference(self.rows):
            row = ordered_row(self.graph, seed, seed, min(self.limit, BASE_NEIGHBORS))
            self.rows[seed] = row
            if self.limit > BASE_NEIGHBORS and len(row) == BASE_NEIGHBORS:
                expand.append(seed)
        if not expand:
            return

        # Сохраняем исходный порядок первых 64 соседей при равных сходствах.
        # Дополнительные строки считаем только для товаров из истории, блоками.
        x = self.interactions
        weighted = x.multiply(1 / np.sqrt(x.getnnz(axis=0))).tocsr()
        transpose = weighted.T.tocsr()
        for block in batched(expand, 128):
            similarities = transpose[list(block)] @ weighted
            for index, seed in enumerate(block):
                row = self.rows[seed]
                used = {item for item, _ in row}
                candidates = ordered_row(similarities, index, seed, self.limit)
                remaining = [pair for pair in candidates if pair[0] not in used]
                row.extend(remaining[: self.limit - len(row)])


class ItemKNN:
    name = "ItemKNN"

    def __init__(self, train: TrainingData, graph: csr_matrix | Neighborhoods, neighbors: int):
        self.bank = graph if isinstance(graph, Neighborhoods) else Neighborhoods(train, graph, neighbors)
        self.neighbors = neighbors
        if neighbors > self.bank.limit:
            raise ValueError("Размер графа меньше запрошенного числа соседей")

    def seeds(self, query: Query):
        if query.user_index is None:
            return sorted(query.positive)
        x = self.bank.interactions
        start, stop = x.indptr[query.user_index : query.user_index + 2]
        return x.indices[start:stop]

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]:
        histories = [self.seeds(query) for query in queries]
        self.bank.prepare({int(seed) for history in histories for seed in history})
        return [
            self.rank_user(query, history, k)
            for query, history in zip(queries, histories, strict=True)
        ]

    def rank_user(self, query: Query, history, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for seed in history:
            for item, value in self.bank.rows[seed][: self.neighbors]:
                if item not in query.seen:
                    scores[item] = scores.get(item, 0.0) + value
        return nsmallest(k, scores.items(), key=lambda entry: (-entry[1], entry[0]))
