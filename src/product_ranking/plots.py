"""Figures for the README and the notebook."""
from pathlib import Path

import matplotlib.pyplot as plt

BLUE, GRAY = "#257de0", "#b8bec6"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2, "lines.solid_capstyle": "round",
})


def methods(result):
    """Average page sales of each method, as a share of the best possible page."""
    mean = result["test"].drop(columns=["week", "area", "visits"]).mean()
    share = (100 * mean / mean["Best possible"]).drop("Best possible").sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(share.index, share, color=[BLUE if name == "Trained model" else GRAY for name in share.index], height=0.65)
    for y, value in enumerate(share):
        ax.text(value + 1, y, f"{value:.0f}%", va="center")
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.set(xlim=(0, 100), xlabel="Sales from the page, as % of the best possible page",
           title="How close each ranking gets to the best page")
    return fig


def stock(result):
    share = {hours: 100 * v for hours, v in result["freshness"].items() if hours > 1}
    names = {4: "Every 4 hours", 12: "Every 12 hours", 24: "Once a day"}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar([names[h] for h in share], share.values(), color=BLUE, width=0.5)
    for x, value in enumerate(share.values()):
        ax.text(x, value + 1.5, f"{value:.0f}%", ha="center")
    ax.grid(False, axis="x")
    ax.tick_params(axis="x", labelcolor=INK, length=0)
    ax.set(ylim=(0, 105), xlabel="How often the page is renewed", ylabel="Page slots in stock (%)", title="Old pages show products that are sold out")
    return fig


def save_all(result, folder: Path) -> None:
    for name, plot in (("methods", methods), ("stock", stock)):
        fig = plot(result)
        fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
