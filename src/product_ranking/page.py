"""Turn a score into the page of an area: the best products, within the shop's mix rules."""
import numpy as np
import pandas as pd

SLOTS = 40
MAX_PER_CATEGORY = 5
AT_LEAST = (12, 8, 4, 0)  # slots kept for essential, fresh, snack and other products


def order_within(score: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Per row, the position of each product inside its group. 0 is the best."""
    order = np.lexsort((-score, np.broadcast_to(group, score.shape)), axis=1)
    sorted_group = group[order]
    new = np.diff(sorted_group, axis=1, prepend=-1) != 0
    index = np.broadcast_to(np.arange(score.shape[1]), score.shape)
    start = np.maximum.accumulate(np.where(new, index, 0), axis=1)
    out = np.empty(score.shape, dtype=int)
    np.put_along_axis(out, order, index - start, axis=1)
    return out


def build_page(score: np.ndarray, available: np.ndarray, category: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """area x slot: the product in each slot. All areas at once."""
    score = np.where(available, score, -np.inf)
    allowed = available & (order_within(score, category) < MAX_PER_CATEGORY)
    score = np.where(allowed, score, -np.inf)
    reserved = allowed & (order_within(score, kind) < np.array(AT_LEAST)[kind])
    # Reserved products first, then the best of the rest. Then sort by score, and equal scores by product number.
    chosen = np.sort(np.lexsort((-score, ~reserved), axis=1)[:, :SLOTS], axis=1)
    order = np.argsort(-np.take_along_axis(score, chosen, axis=1), axis=1, kind="stable")
    return np.take_along_axis(chosen, order, axis=1)


def build_page_in_loop(score: np.ndarray, available: np.ndarray, category: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """The same page, made the way such jobs often start: one table, one area at a time, one type at a time."""
    areas, products = np.nonzero(available)
    table = pd.DataFrame({"area": areas, "product": products, "score": score[areas, products],
                          "category": category[products], "kind": kind[products]})
    result = pd.DataFrame()
    for area in table["area"].unique():
        t = table[table["area"] == area].sort_values("score", ascending=False, kind="stable")
        t = t[t.groupby("category").cumcount() < MAX_PER_CATEGORY]
        picked = pd.DataFrame()
        for k, count in enumerate(AT_LEAST):
            picked = pd.concat([picked, t[t["kind"] == k].head(count)])
        rest = t[~t["product"].isin(picked["product"].to_list())]
        picked = pd.concat([picked, rest.head(SLOTS - len(picked))])
        result = pd.concat([result, picked.sort_index().sort_values("score", ascending=False, kind="stable")])
    return result["product"].to_numpy().reshape(-1, SLOTS).astype(int)


def choose_vendor(page: np.ndarray, vendor_area: np.ndarray, in_stock: np.ndarray, discount: np.ndarray) -> np.ndarray:
    """area x slot: the vendor in the area with the product in stock and the highest discount, or -1."""
    offer = np.where(in_stock, discount, -1.0)
    out = np.full(page.shape, -1)
    for area, products in enumerate(page):
        vendors = np.flatnonzero(vendor_area == area)
        here = offer[np.ix_(vendors, products)]
        best = here.argmax(axis=0)
        out[area] = np.where(here.max(axis=0) >= 0, vendors[best], -1)
    return out
