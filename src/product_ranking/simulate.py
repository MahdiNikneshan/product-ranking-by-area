"""A made-up grocery marketplace: areas, vendors, products, discounts and sales. No real data."""
from dataclasses import dataclass

import numpy as np

from .page import SLOTS, build_page

AREAS, VENDORS, PRODUCTS, CATEGORIES, WEEKS = 60, 600, 1500, 25, 26
TYPES = ["essential", "fresh", "snack", "other"]
SEARCH = 0.02  # share of visitors who see a product that is not on the page


@dataclass
class Market:
    vendor_area: np.ndarray  # area of each vendor, sorted
    category: np.ndarray  # category of each product
    kind: np.ndarray  # type of each product, a number in TYPES
    price: np.ndarray
    offered: np.ndarray  # vendor x product
    discount: np.ndarray  # week x vendor x product
    in_stock: np.ndarray  # week x vendor x product, at the start of the week
    visits: np.ndarray  # week x area
    appeal: np.ndarray  # week x area x product: true chance that a viewer buys. Models never see this.
    views: np.ndarray  # week x area x product
    sales: np.ndarray  # week x area x product
    reaction: np.ndarray  # product: how strongly a discount raises the appeal. Models never see this.


def seen_at(position: np.ndarray) -> np.ndarray:
    """Share of visitors who look at a slot. The first slot is 0."""
    return 0.7 / (1 + position / 8)


def per_area(vendor_area: np.ndarray, values: np.ndarray, how=np.maximum) -> np.ndarray:
    """vendor x product -> area x product."""
    return how.reduceat(values, np.searchsorted(vendor_area, np.arange(AREAS)), axis=0)


def simulate(seed: int = 5) -> Market:
    rng = np.random.default_rng(seed)
    vendor_area = np.sort(np.concatenate([np.arange(AREAS), rng.integers(0, AREAS, VENDORS - AREAS)]))
    category = np.sort(rng.integers(0, CATEGORIES, PRODUCTS))
    kind = rng.permutation(np.arange(CATEGORIES) % len(TYPES))[category]
    offered = rng.random((VENDORS, PRODUCTS)) < rng.uniform(0.1, 0.4, VENDORS)[:, None]
    shape = (WEEKS, VENDORS, PRODUCTS)
    discount = np.where(rng.random(shape) < 0.08, rng.choice([0.1, 0.2, 0.3, 0.4], shape), 0) * offered
    in_stock = (rng.random(shape) < 0.85) & offered
    visits = np.round(rng.lognormal(7.0, 0.7, AREAS) * rng.lognormal(0, 0.1, (WEEKS, AREAS)))

    # Appeal: the product, the taste of the area, a slow drift, and the discount.
    # Some categories react strongly to a discount and others hardly at all.
    product = rng.normal(0, 0.9, PRODUCTS) + rng.normal(0, 0.05, (WEEKS, PRODUCTS)).cumsum(axis=0)
    area = rng.normal(0, 0.5, (AREAS, CATEGORIES))[:, category] + rng.normal(0, 0.4, (AREAS, PRODUCTS))
    reaction = rng.uniform(0, 5, CATEGORIES)[category]

    appeal = np.empty((WEEKS, AREAS, PRODUCTS), dtype=np.float32)
    views, sales = np.zeros_like(appeal), np.zeros_like(appeal)
    score = rng.random((AREAS, PRODUCTS))
    for week in range(WEEKS):
        best_discount = per_area(vendor_area, discount[week] * in_stock[week])
        available = per_area(vendor_area, in_stock[week], np.logical_or)
        appeal[week] = 0.01 * np.exp(product[week] + area + reaction * best_discount)
        # The old page: last two weeks of sales, so what was on top tends to stay on top.
        page = build_page(score, available, category, kind)
        share = np.full((AREAS, PRODUCTS), SEARCH)
        np.put_along_axis(share, page, seen_at(np.arange(SLOTS))[None, :], axis=1)
        views[week] = rng.binomial(visits[week][:, None].astype(int), share) * available
        sales[week] = rng.poisson(views[week] * appeal[week])
        score = sales[max(0, week - 1):week + 1].sum(axis=0) + 0.01 * rng.random((AREAS, PRODUCTS))
    return Market(vendor_area, category, kind, rng.lognormal(1.0, 0.6, PRODUCTS).round(2), offered,
                  discount.astype(np.float32), in_stock, visits, appeal, views, sales, reaction)
