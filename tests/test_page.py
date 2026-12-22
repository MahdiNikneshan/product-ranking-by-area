import numpy as np
import pytest

from product_ranking.page import AT_LEAST, MAX_PER_CATEGORY, SLOTS, build_page, build_page_in_loop, choose_vendor

CATEGORY = np.sort(np.random.default_rng(1).integers(0, 25, 400))
KIND = (np.arange(25) % 4)[CATEGORY]


def example(seed, share=0.8, ties=False):
    rng = np.random.default_rng(seed)
    score = rng.integers(0, 6, (7, 400)).astype(float) if ties else rng.normal(size=(7, 400))
    return score, rng.random((7, 400)) < share


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("ties", [False, True])
def test_both_versions_build_the_same_page(seed, ties):
    score, available = example(seed, ties=ties)
    assert (build_page(score, available, CATEGORY, KIND) == build_page_in_loop(score, available, CATEGORY, KIND)).all()


@pytest.mark.parametrize("seed", range(5))
def test_page_follows_the_mix_rules(seed):
    score, available = example(seed)
    for area, page in enumerate(build_page(score, available, CATEGORY, KIND)):
        assert len(set(page)) == SLOTS
        assert available[area, page].all()
        assert np.bincount(CATEGORY[page]).max() <= MAX_PER_CATEGORY
        assert (np.bincount(KIND[page], minlength=4) >= AT_LEAST).all()
        assert (np.diff(score[area, page]) <= 0).all()


def test_rules_can_push_out_a_better_product():
    score, available = np.zeros((1, 400)), np.ones((1, 400), dtype=bool)
    score[0, KIND == 3] = 10  # "other" products are the best everywhere
    page = build_page(score, available, CATEGORY, KIND)[0]
    assert np.bincount(KIND[page], minlength=4)[3] == SLOTS - sum(AT_LEAST)


def test_vendor_is_in_the_area_has_stock_and_the_best_discount():
    area = np.array([0, 0, 1])
    in_stock = np.array([[True, True, False], [True, False, False], [True, True, True]])
    discount = np.array([[0.1, 0.0, 0.4], [0.3, 0.4, 0.0], [0.4, 0.2, 0.0]])
    page = np.array([[0, 1, 2], [0, 1, 2]])
    assert choose_vendor(page, area, in_stock, discount).tolist() == [[1, 0, -1], [2, 2, 2]]
