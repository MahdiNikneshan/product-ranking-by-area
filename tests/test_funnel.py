import dataclasses

import numpy as np
import pytest

from product_ranking import money
from product_ranking.funnel import (best_offer, fit_stages, forecast_sessions, money_per_order, page_result, predict_rates,
                                    simulate_funnel, true_rates)
from product_ranking.page import build_page, choose_vendor
from product_ranking.scores import available
from product_ranking.simulate import SLOTS, seen_at, simulate


@pytest.fixture(scope="module")
def market():
    return simulate()


@pytest.fixture(scope="module")
def funnel(market):
    return simulate_funnel(market)


@pytest.fixture(scope="module")
def models(market, funnel):
    return fit_stages(market, funnel, [19])


def test_each_step_is_smaller_than_the_one_before(market, funnel):
    views, clicks, baskets, purchases = funnel.counts
    assert (purchases <= baskets).all() and (baskets <= clicks).all()
    assert (purchases == market.sales).all()
    # Clicks are drawn separately from views, so only the average has to fit.
    assert 0.05 < clicks.sum() / views.sum() < 0.3


def test_the_steps_multiply_to_the_true_appeal(market, funnel):
    now = best_offer(market, 23, market.discount[23])
    week = dataclasses.replace(market, reaction=np.zeros_like(market.reaction))
    assert np.allclose(np.prod(true_rates(week, funnel, 23, 0.0), axis=0), np.minimum(market.appeal[23], 0.9))
    low, high = (np.prod(true_rates(market, funnel, 23, d), axis=0) for d in (0.1, 0.3))
    assert (high >= low - 1e-9).all() and now.max() <= 0.4 + 1e-6


def test_platform_pays_no_more_than_the_discount_of_the_chosen_vendor(market, funnel):
    week = 23
    offer = best_offer(market, week, market.discount[week])
    assert (funnel.platform_pays[week] <= offer + 1e-6).all()
    page = build_page(market.appeal[week], available(market, week), market.category, market.kind)
    vendor = choose_vendor(page, market.vendor_area, market.in_stock[week], market.discount[week])
    assert np.allclose(market.discount[week][vendor, page], np.take_along_axis(offer, page, axis=1))


def test_rates_do_not_use_the_future(market, funnel, models):
    """Change everything that happens from week 20 on. The rates for week 20 may not move."""
    later = dataclasses.replace(funnel, counts=[c.copy() for c in funnel.counts])
    for c in later.counts:
        c[20:] = 7
    changed = dataclasses.replace(market, sales=later.counts[3], views=later.counts[0])
    for a, b in zip(predict_rates(models, market, funnel, 20), predict_rates(models, changed, later, 20)):
        assert (a == b).all() and (a >= 0).all() and (a <= 1).all()


def test_cost_of_a_page_by_hand(market, funnel):
    week, area = 23, 4
    buy = market.appeal[week]
    r = page_result(market, funnel, week, buy, buy)
    page = build_page(buy, available(market, week), market.category, market.kind)[area]
    earn, pay = money_per_order(market, funnel, week)
    orders = [1000 * seen_at(np.array(slot)) * buy[area, p] for slot, p in zip(range(SLOTS), page)]
    assert r["orders"][area] == pytest.approx(sum(orders))
    assert r["cost"][area] == pytest.approx(sum(o * pay[area, p] for o, p in zip(orders, page)))
    assert r["profit"][area] == pytest.approx(sum(o * (earn[area, p] - pay[area, p]) for o, p in zip(orders, page)))


def test_session_forecast_uses_only_hours_that_are_over(funnel):
    s = funnel.sessions
    changed = s.copy()
    changed[23, 2, 12:], changed[23, 3:] = 999, 999
    for hours in (0, 12):
        assert (forecast_sessions(s, 23, 2, hours) == forecast_sessions(changed, 23, 2, hours)).all()
    assert np.allclose(forecast_sessions(s, 23, 2, 24), s[23, 2].sum(axis=0))


def test_strictness_meets_the_budget_with_predictions_only(market, funnel):
    fake = {w: market.appeal[w] for w in money.CHOOSE}
    s, budget = money.choose_strictness(market, funnel, fake)
    cost = np.mean([page_result(market, funnel, w, fake[w] * (1 - s * money_per_order(market, funnel, w)[1]), fake[w])["cost"]
                    for w in money.CHOOSE])
    assert 0 < s and cost <= budget
