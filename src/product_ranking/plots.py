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


def discount_effect(result):
    """Clicks, baskets and purchases at each discount: what the model says against the truth."""
    t = result["what_if"]
    sums = t.groupby(["step", "source", "discount"])[["total", "count"]].sum()
    rates = 100 * sums["total"] / sums["count"]
    titles = {"click": "Clicks per view", "basket": "Baskets per click", "purchase": "Purchases per basket"}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3))
    for ax, (step, title) in zip(axes, titles.items()):
        true, model = rates[step]["true"], rates[step]["model"]
        ax.plot(100 * true.index, true, color=GRAY, linewidth=5, label="True")
        ax.plot(100 * model.index, model, color=BLUE, marker="o", markersize=6, label="Model")
        ax.set(title=title, xlabel="Discount (%)", ylim=(0, 1.2 * max(true.max(), model.max())), xticks=[0, 10, 20, 30, 40])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return fig


def budget(result):
    """Products sold against discount cost, from no limit on cost to a strict one."""
    curve, chosen = result["curve"], result["strictness"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(curve["cost"], curve["orders"], color=GRAY, marker="o", markersize=5)
    for strictness, text, shift, align in ((0, "Most sales", (0, -18), "right"), (chosen, "Half the budget", (8, -14), "left")):
        point = curve.loc[strictness]
        ax.plot(point["cost"], point["orders"], "o", color=BLUE, markersize=9)
        ax.annotate(text, (point["cost"], point["orders"]), xytext=shift, textcoords="offset points", ha=align)
    ax.set(xlim=(0, None), ylim=(0, 1.15 * curve["orders"].max()), xlabel="Discount paid by the platform, € per 1,000 sessions",
           ylabel="Products sold per 1,000 sessions", title="The last euros of discount bring few extra sales")
    return fig


def save_money(result, folder: Path) -> None:
    for name, plot in (("discount_effect", discount_effect), ("budget", budget)):
        fig = plot(result)
        fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
