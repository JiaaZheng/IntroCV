"""Draw per-category error rates from the published five-view blur study."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(directory, output):
    primary = pd.read_csv(directory / "category_metrics.csv")
    controls = pd.read_csv(directory / "matched_calibration_by_category.csv")
    clean = primary.query(
        "method == 'five_view_score' and condition == 'clean'"
    ).set_index("category")
    blurred = controls.query("model == 'five_view'").pivot(
        index="category", columns="threshold_source", values=["fpr", "fnr"]
    )
    categories = clean.sort_index().index
    if (
        len(categories) != 12
        or not categories.is_unique
        or not categories.equals(blurred.sort_index().index)
    ):
        raise ValueError("Expected paired results for all 12 categories")

    y = np.arange(len(categories))
    with plt.rc_context(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.4), sharey=True)
        for ax, metric, title in zip(
            axes,
            ["fpr", "fnr"],
            ["False alarms among normal items", "Misses among defective items"],
        ):
            original = 100 * clean.loc[categories, metric].to_numpy()
            fixed = 100 * blurred.loc[categories, (metric, "clean")].to_numpy()
            adapted = 100 * blurred.loc[categories, (metric, "native_blur")].to_numpy()
            for i in y:
                ax.plot(
                    [original[i], fixed[i], adapted[i]],
                    [i - 0.16, i, i + 0.16],
                    color="#CCD5D5",
                    lw=1.2,
                    zorder=1,
                )
            ax.scatter(
                original,
                y - 0.16,
                facecolors="white",
                edgecolors="#334C58",
                marker="o",
                label="Clean input",
                zorder=2,
                s=31,
            )
            ax.scatter(
                fixed,
                y,
                c="#A54B1B",
                marker="D",
                label="Blur, clean calibration",
                zorder=3,
                s=24,
            )
            ax.scatter(
                adapted,
                y + 0.16,
                c="#00746C",
                marker="s",
                label="Blur, matched calibration",
                zorder=4,
                s=24,
            )
            ax.set(
                title=title,
                xlabel="Images (%)",
                xlim=(-2, 102),
                xticks=[0, 25, 50, 75, 100],
            )
            ax.grid(axis="x", color="#E4E9E7", lw=0.8)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        axes[0].set_yticks(y, categories)
        axes[0].invert_yaxis()
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=3,
            frameon=False,
        )
        fig.subplots_adjust(left=0.14, right=0.98, bottom=0.20, top=0.92, wspace=0.10)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.12)
        plt.close(fig)


if __name__ == "__main__":
    default_dir = Path(__file__).resolve().parents[1] / "results" / "crop_blur"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=default_dir)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    draw(args.results, args.output or args.results / "five_view_operating_points.png")
