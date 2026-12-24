from unittest import TestCase

import matplotlib.pyplot as plt
import polars as pl

from pipeline.plots import ranking_curves


class PlotTests(TestCase):
    def test_scales_are_shared_only_within_the_same_metric(self):
        rows = [
            (ds, "test", model, k, .001, .01, .5)
            for ds in ["Beauty_and_Personal_Care", "Books", "Toys_and_Games"]
            for model in ["TopPopular", "ItemKNN", "ALS"]
            for k in [3, 5, 10]
        ]
        frame = pl.DataFrame(rows, orient="row", schema=[
            "dataset", "window", "model", "k", "ndcg", "recall", "coverage",
        ])
        fig = ranking_curves(frame)
        self.addCleanup(plt.close, fig)
        self.assertEqual([ax.get_title() for ax in fig.axes[:3]], ["Beauty", "Books", "Toys"])
        self.assertEqual([ax.get_ylabel() for ax in fig.axes[::3]], ["NDCG@K", "Recall@K", "Coverage@K"])
        for ax in fig.axes:
            self.assertEqual([line.get_label() for line in ax.lines], ["ALS", "ItemKNN", "TopPopular"])
            self.assertEqual(list(ax.get_xticks()), [3, 5, 10])
        self.assertEqual(fig.axes[0].get_ylim(), fig.axes[2].get_ylim())
        self.assertLess(fig.axes[0].get_ylim()[1], fig.axes[3].get_ylim()[1])
