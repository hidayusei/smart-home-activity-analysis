"""Recreate a figure from four rounded, published condition means (G-37, Table 4)."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "weighted_f1": "Weighted-F1"}


def compare_means(table: pd.DataFrame) -> pd.DataFrame:
    """Attach both method names and their scores; each pair is one transfer direction."""
    index = ["source", "target"]
    required = index + ["role", "method", *METRICS]
    if table.empty or table[required].isna().any().any():
        raise ValueError("Missing published condition or score")
    if not set(table["role"]).issubset({"fixed", "comparison"}):
        raise ValueError("Unexpected condition role")
    if table.duplicated(index + ["role"]).any():
        raise ValueError("Duplicate condition role in a transfer direction")
    if not table[list(METRICS)].apply(lambda s: s.between(0, 1)).all().all():
        raise ValueError("Scores must be between zero and one")
    records = []
    for (source, target), group in table.groupby(index, sort=False):
        rows = group.set_index("role")
        if set(rows.index) != {"fixed", "comparison"}:
            raise ValueError(f"Incomplete method pair for {source} to {target}")
        for key, metric in METRICS.items():
            fixed, alternative = rows.at["fixed", key], rows.at["comparison", key]
            records.append(dict(source=source, target=target, metric=metric,
                                fixed_method=rows.at["fixed", "method"],
                                comparison_method=rows.at["comparison", "method"],
                                fixed=fixed, comparison=alternative,
                                difference=round(alternative - fixed, 4)))
    return pd.DataFrame(records)


def draw_comparison(pairs: pd.DataFrame):
    groups = list(pairs.groupby(["source", "target"], sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.85),
                             squeeze=False, sharey=True)
    ink, accent, muted = "#202b36", "#006b64", "#697483"
    for ax, ((source, target), points) in zip(axes[0], groups):
        ax.set_title(f"{source} to {target}", loc="left", weight="bold", color=ink, pad=27)
        ax.text(0, 1.04, f"{points.fixed_method.iloc[0]}  /  {points.comparison_method.iloc[0]}",
                transform=ax.transAxes, fontsize=9, color=muted)
        for y, row in enumerate(points.itertuples(index=False)):
            ax.plot([row.fixed, row.comparison], [y, y], color="#a5b2bc", lw=2, zorder=1)
            ax.scatter(row.fixed, y, facecolor="white", edgecolor=muted, s=64, zorder=2)
            ax.scatter(row.comparison, y, color=accent, marker="D", s=37, zorder=3)
            ax.annotate(f"{row.fixed:.4f}", (row.fixed, y), xytext=(0, -15),
                        textcoords="offset points", ha="center", color=muted, fontsize=9)
            ax.annotate(f"{row.comparison:.4f}", (row.comparison, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", color=accent, fontsize=9)
        ax.set_yticks(range(len(points)), points.metric)
        ax.set_ylim(len(points) - .55, -.60)
        ax.set_xlim(0, .67)
        ax.set_xlabel("Mean score across 10 training seeds")
        ax.grid(axis="x", color="#e3e8eb", lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=ink)
        for spine in ax.spines.values():
            spine.set_visible(False)
    legend = [Line2D([], [], color=muted, mfc="white", marker="o", ls="", label="Fixed event count"),
              Line2D([], [], color=accent, marker="D", ls="", label="Comparison method")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=.12, right=.98, top=.78, bottom=.23, wspace=.15)
    return fig


def main():
    table = pd.read_csv(ROOT / "data" / "published_comparison.csv")
    figure = draw_comparison(compare_means(table))
    destination = ROOT / "results" / "window_comparison.png"
    destination.parent.mkdir(exist_ok=True)
    figure.savefig(destination, dpi=160, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
