"""Графики состава выборок и метрик генераторов."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

WINDOW_COLORS = {"valid": "#2864a0", "test": "#c66631"}
MODEL_COLORS = {"TopPopular": "#2864a0", "ItemKNN": "#c66631", "ALS": "#198475"}


def plot_users(dataset: str, n: int, windows: dict, output: Path) -> None:
    stages = {
        "novel_positive_users": "Есть новый релевантный товар",
        "users_with_train_history": "Есть история в train",
        "users_with_positive_train_history": "Есть положительная история",
        "users_with_profile": "Профиль в ядре или Fold-in",
        "users_with_relevant_core_items": "Есть релевантный товар в ядре",
    }
    fig = Figure(figsize=(10.5, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for index, window in enumerate(windows):
        offset = (index - (len(windows) - 1) / 2) * 0.36
        values = [windows[window][key] for key in stages]
        bars = ax.barh(
            [i + offset for i in range(len(stages))], values, height=0.32,
            label=window, color=WINDOW_COLORS[window],
        )
        ax.bar_label(bars, labels=[f"{value:,}".replace(",", " ") for value in values], padding=4)
    ax.set_yticks(range(len(stages)), stages.values())
    ax.invert_yaxis()
    ax.set_xlim(0, 1.17 * max(1, *(window["novel_positive_users"] for window in windows.values())))
    ax.set_xlabel("Пользователи")
    ax.set_title(f"{dataset} · доступность рекомендаций при n={n}", loc="left")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output, dpi=180)


def plot_metrics(dataset: str, n: int, reports: dict[str, list[dict]], output: Path) -> None:
    fig = Figure(figsize=(18, 4 * len(reports)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(reports), 3, sharex="col", sharey="col", squeeze=False)
    maxima = [0.0, 0.0, 0.0]
    for row, window in enumerate(reports):
        models = reports[window]
        ks = [report["k"] for report in models[0]["metrics"]]
        for col, key in enumerate(("recall", "ndcg", "coverage")):
            ax = axes[row, col]
            width = 0.74 / len(models)
            for position, model in enumerate(models):
                values = [
                    report[key]
                    for report in model["metrics"]
                ]
                labels = ["н/д" if value is None else f"{100 * value:.3g}" for value in values]
                bars = ax.bar(
                    [i - 0.37 + width * (position + 0.5) for i in range(len(ks))],
                    [100 * value if value is not None else 0 for value in values],
                    width * 0.9, label=model["model"], color=MODEL_COLORS[model["model"]],
                )
                maxima[col] = max(maxima[col], *(100 * (value or 0) for value in values))
                ax.bar_label(bars, labels=labels, padding=3, fontsize=7.5, rotation=90)
            ax.set_xticks(range(len(ks)), [f"K={k}" for k in ks])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 0:
                ax.set_title({"recall": "Recall", "ndcg": "NDCG", "coverage": "Coverage"}[key])
            if col == 0:
                ax.set_ylabel(f"{window}, %")
    for col, maximum in enumerate(maxima):
        axes[0, col].set_ylim(0, 1.24 * maximum if maximum else 1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle(f"{dataset} · n={n} · все оцениваемые пользователи")
    fig.savefig(output, dpi=180)
