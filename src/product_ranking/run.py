"""Run the full analysis: python -m product_ranking.run

Models learn from weeks 16-19, choices are made on weeks 20-22, and weeks 23-25 are the test.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .page import build_page, build_page_in_loop, choose_vendor
from .scores import FEATURES, POINTS, VIEW_POINTS, available, fit, model_score, simple_scores
from .simulate import AREAS, SLOTS, TYPES, Market, seen_at, simulate

LEARN, CHOOSE, TEST = range(16, 20), range(20, 23), range(23, 26)
WEIGHTS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
MODEL, NAIVE = "Trained model", "Trained model, ignores views"


def page_sales(m: Market, week: int, score: np.ndarray) -> np.ndarray:
    """Expected sales per 1,000 visits from the page of each area, using the true appeal."""
    page = build_page(score, available(m, week), m.category, m.kind)
    return (np.take_along_axis(m.appeal[week], page, axis=1) * seen_at(np.arange(SLOTS))).sum(axis=1) * 1000


def compare(m: Market, weeks, models: dict, weights: dict) -> pd.DataFrame:
    """One row per week and area, one column per method."""
    rows = []
    for week in weeks:
        scores = simple_scores(m, week, weights) | {name: model_score(model, m, week) for name, model in models.items()}
        scores["Best possible"] = m.appeal[week]
        rows.append(pd.DataFrame({name: page_sales(m, week, s) for name, s in scores.items()}).assign(
            week=week, area=np.arange(AREAS), visits=m.visits[week]))
    return pd.concat(rows, ignore_index=True)


def gain(result: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0) -> dict:
    """How much more `a` sells than `b`, in percent. The interval resamples whole areas."""
    by_area = result.groupby("area")[[a, b]].mean()
    pick = np.random.default_rng(seed).integers(0, len(by_area), (n, len(by_area)))
    ratio = by_area[a].to_numpy()[pick].sum(axis=1) / by_area[b].to_numpy()[pick].sum(axis=1) - 1
    return {"percent": 100 * (by_area[a].sum() / by_area[b].sum() - 1),
            "interval": [100 * float(v) for v in np.percentile(ratio, [2.5, 97.5])],
            "areas_better": int((by_area[a] > by_area[b]).sum())}


def freshness(m: Market, score: np.ndarray, week: int, every=(1, 4, 12, 24), seed: int = 0) -> dict[int, float]:
    """Share of page slots that can be ordered, when the page is renewed every so many hours."""
    rng = np.random.default_rng(seed)
    sells_out, comes_back = np.where(m.discount[week] > 0, 0.08, 0.02), 0.08  # chance per hour
    now, states = m.in_stock[week].copy(), []
    for _ in range(7 * 24):
        chance = rng.random(now.shape, dtype=np.float32)
        now = np.where(now, chance > sells_out, chance < comes_back) & m.offered
        states.append(now)
    out = {}
    for hours in every:
        share = []
        for start in range(0, len(states), hours):
            stock = states[start]
            can = np.logical_or.reduceat(stock, np.searchsorted(m.vendor_area, np.arange(AREAS)), axis=0)
            page = build_page(score, can, m.category, m.kind)
            vendor = choose_vendor(page, m.vendor_area, stock, m.discount[week])
            share += [states[h][vendor, page].mean() for h in range(start, min(start + hours, len(states)))]
        out[hours] = float(np.mean(share))
    return out


def speed(m: Market, score: np.ndarray, week: int, copies: int = 10) -> dict:
    """Seconds to build all pages, for `copies` times as many areas. Both versions must give the same pages."""
    s, can = np.tile(score, (copies, 1)), np.tile(available(m, week), (copies, 1))
    t0 = time.perf_counter()
    slow = build_page_in_loop(s, can, m.category, m.kind)
    t1 = time.perf_counter()
    fast = build_page(s, can, m.category, m.kind)
    t2 = time.perf_counter()
    assert (slow == fast).all()
    return {"areas": len(s), "offers": int(can.sum()), "loop_seconds": t1 - t0, "all_at_once_seconds": t2 - t1}


def analysis(m: Market | None = None) -> dict:
    m = m or simulate()
    tried = pd.DataFrame({w: compare(m, CHOOSE, {}, {POINTS: w, VIEW_POINTS: w})[[POINTS, VIEW_POINTS]].mean() for w in WEIGHTS})
    weights = tried.idxmax(axis=1).to_dict()
    models = {MODEL: fit(m, LEARN), NAIVE: fit(m, LEARN, correct_for_views=False)}
    choose = compare(m, CHOOSE, models, weights)
    result = compare(m, TEST, models, weights)
    score = model_score(models[MODEL], m, TEST[0])
    return {"market": m, "weights": weights, "tried": tried, "models": models, "choose": choose, "test": result,
            "freshness": freshness(m, score, TEST[0]), "speed": speed(m, score, TEST[0])}


def summary(r: dict) -> dict:
    """The numbers quoted in the README, except the timings."""
    test = r["test"].drop(columns=["week", "area", "visits"]).mean()
    m = r["market"]
    return {"offers": int(m.offered.sum()), "weights": r["weights"],
            "sales_per_1000_visits": test.to_dict(), "share_of_best_possible": (test / test["Best possible"]).to_dict(),
            "model_vs_points": gain(r["test"], MODEL, POINTS),
            "model_vs_view_points": gain(r["test"], MODEL, VIEW_POINTS),
            "model_vs_ignoring_views": gain(r["test"], MODEL, NAIVE),
            "importance": dict(zip(FEATURES, r["models"][MODEL].feature_importances_.round(3).tolist())),
            "can_be_ordered": {str(k): v for k, v in r["freshness"].items()}}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    (root / "figures").mkdir(exist_ok=True)
    result = analysis()
    plots.save_all(result, root / "figures")
    for name, content in (("metrics", summary(result)), ("timings", result["speed"])):
        text = json.dumps(content, indent=2, default=float)
        (root / "figures" / f"{name}.json").write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
