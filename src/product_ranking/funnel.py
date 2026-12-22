"""What a discount does to clicks, baskets and purchases, and what a place on the page costs. No real data."""
from dataclasses import dataclass

import numpy as np
from xgboost import XGBRegressor

from .page import SLOTS, build_page
from .scores import LOOK_BACK, available, known
from .simulate import AREAS, CATEGORIES, PRODUCTS, WEEKS, Market, seen_at

STAGES = ["click", "basket", "purchase"]
FEATURES = ["area_rate", "country_rate", "discount", "past_discount", "price", "category"]
PRIOR = {"click": 200, "basket": 20, "purchase": 10}  # below this many tries, trust the country more than the area


@dataclass
class Funnel:
    counts: list[np.ndarray]  # views, clicks, baskets, purchases: each week x area x product
    split: np.ndarray  # step x product: how much of the appeal works at each step. Models never see this.
    commission: np.ndarray  # product: share of the price that the platform earns
    platform_pays: np.ndarray  # week x area x product: discount paid by the platform, as a share of the price
    sessions: np.ndarray  # week x day x hour x area


def best_offer(m: Market, week: int, values: np.ndarray) -> np.ndarray:
    """vendor x product -> area x product, for the vendor that `choose_vendor` would pick."""
    offer = np.where(m.in_stock[week], m.discount[week], -1.0)
    out = np.zeros((AREAS, PRODUCTS))
    for area in range(AREAS):
        vendors = np.flatnonzero(m.vendor_area == area)
        out[area] = values[vendors[offer[vendors].argmax(axis=0)], np.arange(PRODUCTS)]
    return out * available(m, week)


def simulate_funnel(m: Market, seed: int = 11) -> Funnel:
    """Split the sales of the market into steps. Views and sales stay exactly the same."""
    rng = np.random.default_rng(seed)
    # Every product loses people at different steps: some are clicked a lot and bought little.
    split = rng.dirichlet([18, 8, 4], PRODUCTS).T
    appeal = np.minimum(m.appeal, 0.9)
    rates = [appeal ** s for s in split]
    purchases = m.sales
    baskets = purchases + rng.poisson(m.views * rates[0] * rates[1] * (1 - rates[2]))
    clicks = baskets + rng.poisson(m.views * rates[0] * (1 - rates[1]))

    # A discount is paid by the vendor, by the platform, or by both.
    share = rng.choice([0, 0.5, 1], m.discount.shape, p=[0.4, 0.3, 0.3])
    platform_pays = np.stack([best_offer(m, w, m.discount[w] * share[w]) for w in range(WEEKS)])

    # Sessions per hour: busy weekends, busy evenings, and days that are suddenly busy or quiet in one area.
    hour = np.arange(24)
    of_day = 0.05 + np.exp(-((hour - 12.5) / 2) ** 2) + 1.6 * np.exp(-((hour - 19) / 2.2) ** 2)
    of_week = np.array([0.9, 0.9, 0.95, 1.0, 1.2, 1.3, 1.1])
    busy = of_week[None, :, None] * rng.lognormal(0, 0.25, (WEEKS, 7, AREAS))
    expected = busy[:, :, None] * of_day[None, None, :, None]
    expected *= m.visits[:, None, None] / expected.sum(axis=(1, 2), keepdims=True)
    return Funnel([m.views, clicks, baskets, purchases], split, rng.uniform(0.1, 0.25, CATEGORIES)[m.category],
                  platform_pays, rng.poisson(expected))


def true_rates(m: Market, f: Funnel, week: int, discount: float) -> list[np.ndarray]:
    """The real chance of each step if every product had this discount. Only to check the models."""
    now = best_offer(m, week, m.discount[week])
    appeal = np.minimum(m.appeal[week] * np.exp(m.reaction * (discount - now)), 0.9)
    return [appeal ** s for s in f.split]


def stage_table(m: Market, f: Funnel, week: int, stage: int, base: dict, discount: float | None = None) -> np.ndarray:
    """Features known when the week starts. `discount` asks "what if": the same discount for every product."""
    past = slice(week - LOOK_BACK, week)
    tries, wins = f.counts[stage][past].sum(axis=0), f.counts[stage + 1][past].sum(axis=0)
    prior = PRIOR[STAGES[stage]]
    average = wins.sum() / tries.sum()
    country = np.broadcast_to((wins.sum(axis=0) + prior * average) / (tries.sum(axis=0) + prior), tries.shape)
    k = base | {"country_rate": country, "area_rate": (wins + prior * country) / (tries + prior)}
    if discount is not None:
        k["discount"] = np.full(tries.shape, discount)
    return np.stack([k[name] for name in FEATURES], axis=-1).reshape(AREAS * PRODUCTS, -1).astype(np.float32)


def fit_stages(m: Market, f: Funnel, weeks) -> list[XGBRegressor]:
    """One model per step: clicks per view, baskets per click, purchases per basket."""
    models, base = [], {w: known(m, w) for w in weeks}
    for stage in range(len(STAGES)):
        x = np.vstack([stage_table(m, f, w, stage, base[w]) for w in weeks])
        tries, wins = (f.counts[s][list(weeks)].reshape(-1) for s in (stage, stage + 1))
        seen = tries > 0
        model = XGBRegressor(objective="count:poisson", n_estimators=150, learning_rate=0.1, max_bin=1024, max_depth=5,
                             min_child_weight=5, subsample=0.8, colsample_bytree=0.8, n_jobs=6, random_state=0, base_score=1.0)
        models.append(model.fit(x[seen], wins[seen], base_margin=np.log(tries[seen])))
    return models


def predict_rates(models, m: Market, f: Funnel, week: int, discount: float | None = None) -> list[np.ndarray]:
    base = known(m, week)
    return [np.minimum(model.predict(stage_table(m, f, week, s, base, discount)).reshape(AREAS, PRODUCTS), 1)
            for s, model in enumerate(models)]


def money_per_order(m: Market, f: Funnel, week: int) -> tuple[np.ndarray, np.ndarray]:
    """What the platform earns and what it pays in discount when one product is sold, in euros."""
    return np.broadcast_to(m.price * f.commission, (AREAS, PRODUCTS)), m.price * f.platform_pays[week]


def page_result(m: Market, f: Funnel, week: int, score: np.ndarray, buy: np.ndarray) -> dict[str, np.ndarray]:
    """Per area, for 1,000 sessions: products sold (orders), discount cost and profit of the page, if `buy` is the chance to buy."""
    page = build_page(score, available(m, week), m.category, m.kind)
    earn, pay = money_per_order(m, f, week)
    take = lambda table: np.take_along_axis(table, page, axis=1)
    orders = 1000 * seen_at(np.arange(SLOTS)) * take(buy)
    return {"orders": orders.sum(axis=1), "cost": (orders * take(pay)).sum(axis=1),
            "profit": (orders * (take(earn) - take(pay))).sum(axis=1)}


def forecast_sessions(sessions: np.ndarray, week: int, day: int, hours_seen: int = 0) -> np.ndarray:
    """Sessions of a day per area. Before the day: the average of the same weekday in the last weeks.

    With `hours_seen` hours already over, the rest of the day is scaled by how busy those hours were.
    """
    usual = sessions[week - LOOK_BACK:week, day].mean(axis=0)  # hour x area
    if hours_seen == 0:
        return usual.sum(axis=0)
    so_far, expected = sessions[week, day, :hours_seen].sum(axis=0), usual[:hours_seen].sum(axis=0)
    # Few sessions say little, so they move the forecast only a little.
    busy = (so_far + 20) / (expected + 20)
    return so_far + busy * usual[hours_seen:].sum(axis=0)
