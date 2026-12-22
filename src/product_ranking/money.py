"""Run the discount cost analysis: python -m product_ranking.money

Same periods as `run`: learn from weeks 16-19, choose on weeks 20-22, test on weeks 23-25.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import plots
from .funnel import (STAGES, fit_stages, forecast_sessions, money_per_order, page_result, predict_rates, simulate_funnel,
                     true_rates)
from .run import CHOOSE, LEARN, TEST, gain
from .scores import available, fit, model_score
from .simulate import AREAS, CATEGORIES, Market, simulate

DISCOUNTS = [0, 0.1, 0.2, 0.3, 0.4]
STRICTNESS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5]  # how much one euro of discount counts against a product
ORDERS, BUDGET, PROFIT = "Most sales", "Half the discount budget", "Most profit"


def what_if(m: Market, f, models, week: int) -> pd.DataFrame:
    """Rates at each discount, predicted and true. One row per discount and category, averaged over products on sale."""
    rows, on_sale = [], available(m, week)
    for discount in DISCOUNTS:
        found = {"model": predict_rates(models, m, f, week, discount), "true": true_rates(m, f, week, discount)}
        for source, rates in found.items():
            for name, table in zip(STAGES + ["buy"], rates + [np.prod(rates, axis=0)]):
                total = np.bincount(m.category, (table * on_sale).sum(axis=0), minlength=CATEGORIES)
                count = np.bincount(m.category, on_sale.sum(axis=0), minlength=CATEGORIES)
                rows.append(pd.DataFrame({"discount": discount, "source": source, "step": name,
                                          "category": np.arange(CATEGORIES), "total": total, "count": count}))
    return pd.concat(rows, ignore_index=True)


def rate(table: pd.DataFrame, by: list[str]) -> pd.Series:
    sums = table.groupby(by)[["total", "count"]].sum()
    return sums["total"] / sums["count"]


def choose_strictness(m: Market, f, buy: dict) -> tuple[float, float]:
    """The lowest strictness that is expected to halve the discount cost, using predictions only."""
    cost = {}
    for s in STRICTNESS:
        cost[s] = np.mean([page_result(m, f, w, buy[w] * (1 - s * money_per_order(m, f, w)[1]), buy[w])["cost"] for w in CHOOSE])
    budget = cost[0] / 2
    return next(s for s in STRICTNESS if cost[s] <= budget), budget


def compare_money(m: Market, f, buy: dict, strictness: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """True orders, cost and profit on the test weeks, per ranking, and for every strictness."""
    rows, curve = [], []
    for week in TEST:
        earn, pay = money_per_order(m, f, week)
        scores = {ORDERS: buy[week], BUDGET: buy[week] * (1 - strictness * pay), PROFIT: buy[week] * (earn - pay)}
        for name, score in scores.items():
            rows.append(pd.DataFrame(page_result(m, f, week, score, m.appeal[week])).assign(
                ranking=name, week=week, area=np.arange(AREAS)))
        for s in STRICTNESS:
            r = page_result(m, f, week, buy[week] * (1 - s * pay), m.appeal[week])
            curve.append({"strictness": s, "orders": r["orders"].mean(), "cost": r["cost"].mean()})
    return pd.concat(rows, ignore_index=True), pd.DataFrame(curve).groupby("strictness").mean()


def day_ahead(m: Market, f, buy: dict, strictness: float, hours=(0, 10, 12, 14)) -> pd.DataFrame:
    """How far off the forecast of a day is per area, in percent, for sessions and for discount cost."""
    out = []
    for hours_seen in hours:
        miss, total = np.zeros(2), np.zeros(2)
        for week in TEST:
            score = buy[week] * (1 - strictness * money_per_order(m, f, week)[1])
            expected, real = (page_result(m, f, week, score, b)["cost"] / 1000 for b in (buy[week], m.appeal[week]))
            for day in range(7):
                guess, actual = forecast_sessions(f.sessions, week, day, hours_seen), f.sessions[week, day].sum(axis=0)
                miss += np.abs(guess - actual).sum(), np.abs(guess * expected - actual * real).sum()
                total += actual.sum(), (actual * real).sum()
        out.append({"hours_seen": hours_seen, "sessions": 100 * miss[0] / total[0], "discount_cost": 100 * miss[1] / total[1]})
    return pd.DataFrame(out).set_index("hours_seen")


def analysis(m: Market | None = None) -> dict:
    m = m or simulate()
    f = simulate_funnel(m)
    models = fit_stages(m, f, LEARN)
    buy = {w: np.prod(predict_rates(models, m, f, w), axis=0) for w in [*CHOOSE, *TEST]}
    strictness, budget = choose_strictness(m, f, buy)
    result, curve = compare_money(m, f, buy, strictness)
    return {"market": m, "funnel": f, "models": models, "buy": buy, "strictness": strictness, "budget": budget,
            "result": result, "curve": curve, "what_if": what_if(m, f, models, TEST[0]),
            "day_ahead": day_ahead(m, f, buy, strictness)}


def summary(r: dict) -> dict:
    """The numbers quoted in the README."""
    m, f, table, result = r["market"], r["funnel"], r["what_if"], r["result"]
    rates = rate(table, ["source", "step", "discount"])
    by_category = rate(table[table["step"] == "buy"], ["source", "category", "discount"]).unstack("discount")
    lift = by_category[0.2] / by_category[0]
    wide = {k: result.pivot(index=["week", "area"], columns="ranking", values=k).reset_index() for k in ("orders", "cost", "profit")}
    # One model that predicts sales directly, as in `run`, to see what splitting it into steps costs.
    direct = fit(m, LEARN)
    one_model = np.mean([page_result(m, f, w, model_score(direct, m, w), m.appeal[w])["orders"].mean() for w in TEST])
    expected = np.mean([page_result(m, f, w, r["buy"][w], r["buy"][w])["orders"].mean() for w in TEST])
    mean = result.groupby("ranking")[["orders", "cost", "profit"]].mean()
    return {"rates": {s: {step: rates[s][step].to_dict() for step in STAGES + ["buy"]} for s in ("model", "true")},
            "category_lift_at_20": {"model_range": [lift["model"].min(), lift["model"].max()],
                                    "true_range": [lift["true"].min(), lift["true"].max()],
                                    "correlation": float(np.corrcoef(lift["model"], lift["true"])[0, 1])},
            "strictness": r["strictness"], "budget": r["budget"], "per_1000_sessions": mean.to_dict("index"),
            "budget_vs_orders": {k: gain(wide[k], BUDGET, ORDERS) for k in wide},
            "profit_vs_orders": {k: gain(wide[k], PROFIT, ORDERS) for k in wide},
            "steps_vs_one_model_percent": 100 * (mean.loc[ORDERS, "orders"] / one_model - 1),
            "expected_vs_real_orders_percent": 100 * (expected / mean.loc[ORDERS, "orders"] - 1),
            "forecast_error_percent": r["day_ahead"].to_dict("index")}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    (root / "figures").mkdir(exist_ok=True)
    result = analysis()
    plots.save_money(result, root / "figures")
    text = json.dumps(summary(result), indent=2, default=float)
    (root / "figures" / "money.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
