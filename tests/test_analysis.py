import dataclasses

import numpy as np
import pytest

from product_ranking import run
from product_ranking.scores import FEATURES, POINTS, VIEW_POINTS, available, fit, known, model_score, rank_points, simple_scores
from product_ranking.simulate import simulate


WEIGHTS = {POINTS: 0.05, VIEW_POINTS: 0.05}


@pytest.fixture(scope="module")
def market():
    return simulate()


@pytest.fixture(scope="module")
def model(market):
    return fit(market, range(18, 20))


def test_simulation_is_repeatable_and_consistent(market):
    again = simulate()
    assert (again.sales == market.sales).all()
    assert (market.in_stock <= market.offered).all()
    assert (market.sales[market.views == 0] == 0).all()
    for week in (0, 10, 25):
        assert (market.views[week][~available(market, week)] == 0).all()


def test_scores_do_not_use_the_future_or_the_hidden_truth(market, model):
    """Change everything that is not known on the first day of week 20. No score may move."""
    rng = np.random.default_rng(0)
    later = dataclasses.replace(market, appeal=rng.random(market.appeal.shape), sales=market.sales.copy(),
                                views=market.views.copy(), discount=market.discount.copy(), in_stock=market.in_stock.copy())
    later.sales[20:], later.views[20:] = 99, 100
    later.discount[21:], later.in_stock[21:] = 0.4, True
    for name, table in known(market, 20).items():
        assert np.allclose(table, known(later, 20)[name]), name
    assert (model_score(model, market, 20) == model_score(model, later, 20)).all()


def test_rank_points():
    assert rank_points(np.array([[5.0, 1.0, 1.0, 9.0]])).tolist() == [[0.75, 0.375, 0.375, 1.0]]


def test_periods_do_not_overlap():
    assert max(run.LEARN) < min(run.CHOOSE) and max(run.CHOOSE) < min(run.TEST)


def test_no_method_beats_the_best_possible_page(market, model):
    r = run.compare(market, run.TEST, {"Trained model": model}, WEIGHTS)
    methods = [c for c in r.columns if c not in ("week", "area", "visits", "Best possible")]
    # The page rules make "best possible" a very good page, not a proven maximum: allow a tiny difference.
    assert (r[methods].max(axis=1) <= r["Best possible"] * 1.001).all()


def test_gain_of_a_method_over_itself_is_zero(market):
    r = run.compare(market, [23], {}, WEIGHTS)
    r["Copy"] = r["Sales per view"]
    assert run.gain(r, "Copy", "Sales per view") == {"percent": 0, "interval": [0, 0], "areas_better": 0}


def test_all_scores_cover_every_product(market):
    for score in simple_scores(market, 20, WEIGHTS).values():
        assert score.shape == market.sales[20].shape and np.isfinite(score).all()
    assert len(FEATURES) == len(set(FEATURES))
