"""ItemKNN с ограниченным графом косинусных соседей."""

from heapq import nsmallest

import numpy as np
from implicit.nearest_neighbours import ItemItemRecommender
from scipy.sparse import csr_matrix

from .common import Query, TrainingData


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


class ItemKNN:
    name = "ItemKNN"

    def __init__(self, train: TrainingData, graph: csr_matrix, neighbors: int):
        self.interactions = train.interactions
        self.graph = graph
        self.neighbors = neighbors

    def rank(self, queries: list[Query], k: int) -> list[list[tuple[int, float]]]:
        return [self.rank_user(query, k) for query in queries]

    def rank_user(self, query: Query, k: int) -> list[tuple[int, float]]:
        user = query.user_index
        if user is None:
            seeds = sorted(query.positive)
        else:
            start, stop = self.interactions.indptr[user : user + 2]
            seeds = self.interactions.indices[start:stop]
        scores: dict[int, float] = {}
        for seed in seeds:
            start, stop = self.graph.indptr[seed : seed + 2]
            ids = self.graph.indices[start:stop]
            similarities = self.graph.data[start:stop]
            rank = np.lexsort((ids, -similarities))
            neighbors = rank[(ids[rank] != seed) & (similarities[rank] > 0)][: self.neighbors]
            for neighbor in neighbors:
                item = int(ids[neighbor])
                if item not in query.seen:
                    scores[item] = scores.get(item, 0.0) + float(similarities[neighbor])

        return nsmallest(k, scores.items(), key=lambda entry: (-entry[1], entry[0]))
