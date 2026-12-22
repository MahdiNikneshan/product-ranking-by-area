"""Ways to score every product in every area for one week, using only what is known when the week starts."""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .simulate import AREAS, CATEGORIES, PRODUCTS, Market, per_area

LOOK_BACK = 4  # weeks
POINTS, VIEW_POINTS = "Sales and discount points", "Sales per view and discount points"
PRIOR = 200  # views: with fewer than this, trust the wider average more than the area's own numbers
FEATURES = ["area_rate", "country_rate", "category_rate", "discount", "price", "vendors", "category", "past_discount"]


def known(m: Market, week: int) -> dict[str, np.ndarray]:
    """area x product tables of what is known at the start of `week`."""
    past = slice(week - LOOK_BACK, week)
    sales, views = m.sales[past].sum(axis=0), m.views[past].sum(axis=0)
    country = np.broadcast_to((sales.sum(axis=0) + 1) / (views.sum(axis=0) + 100), sales.shape)
    one_hot = np.eye(CATEGORIES)[m.category]
    # How much this area likes the category, compared with the country.
    liked = ((sales @ one_hot + 5) / ((views * country) @ one_hot + 5))[:, m.category]
    expected = country * liked
    offers = [per_area(m.vendor_area, m.discount[w] * m.in_stock[w]) for w in range(week - LOOK_BACK, week + 1)]
    return {"sales": sales, "views": views, "discount": offers[-1], "past_discount": np.mean(offers[:-1], axis=0),
            "country_rate": country, "category_rate": expected,
            "area_rate": (sales + PRIOR * expected) / (views + PRIOR),
            "vendors": per_area(m.vendor_area, m.in_stock[week].astype(int), np.add),
            "price": np.broadcast_to(m.price, sales.shape), "category": np.broadcast_to(m.category, sales.shape)}


def available(m: Market, week: int) -> np.ndarray:
    return per_area(m.vendor_area, m.in_stock[week], np.logical_or)


def rank_points(values: np.ndarray) -> np.ndarray:
    """0 for the lowest product in the area, 1 for the highest. Equal values get equal points."""
    return pd.DataFrame(values).rank(axis=1, pct=True).to_numpy()


def simple_scores(m: Market, week: int, weights: dict[str, float]) -> dict[str, np.ndarray]:
    k = known(m, week)
    sales, discount = k["sales"], k["discount"]
    small = 1e-6 * k["country_rate"]  # only decides between equal scores
    return {"Highest discount": discount + small,
            "Best sellers, whole country": np.broadcast_to(sales.sum(axis=0), sales.shape) + small,
            "Best sellers in the area": sales + small,
            "Sales per view": k["area_rate"],
            POINTS: rank_points(sales) + weights[POINTS] * rank_points(discount) + small,
            VIEW_POINTS: rank_points(k["area_rate"]) + weights[VIEW_POINTS] * rank_points(discount) + small}


def table(m: Market, week: int, features: list[str]) -> np.ndarray:
    k = known(m, week)
    return np.stack([k[f] for f in features], axis=-1).reshape(AREAS * PRODUCTS, -1).astype(np.float32)


def fit(m: Market, weeks, correct_for_views: bool = True, features: list[str] = FEATURES) -> XGBRegressor:
    """Predict sales. With `correct_for_views` the model learns sales per view, not sales."""
    x = np.vstack([table(m, w, features) for w in weeks])
    views, sales = m.views[list(weeks)].reshape(-1), m.sales[list(weeks)].reshape(-1)
    seen = views > 0
    model = XGBRegressor(objective="count:poisson", n_estimators=150, learning_rate=0.1, max_bin=1024, max_depth=5,
                         min_child_weight=5, subsample=0.8, colsample_bytree=0.8, n_jobs=6, random_state=0, base_score=1.0)
    model.fit(x[seen], sales[seen], base_margin=np.log(views[seen]) if correct_for_views else None)
    model.used = features
    return model


def model_score(model: XGBRegressor, m: Market, week: int) -> np.ndarray:
    return model.predict(table(m, week, model.used)).reshape(AREAS, PRODUCTS)
