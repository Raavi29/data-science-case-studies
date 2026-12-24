import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from probability_simulations import (  # noqa: E402
    coin_toss_prob,
    dice_sum_prob,
    at_least_one_six,
    discrete_rv_moments,
)


def test_coin_is_roughly_fair():
    h, t = coin_toss_prob(n=20_000, seed=1)
    assert abs(h - 0.5) < 0.03
    assert abs(h + t - 1.0) < 1e-9


def test_dice_sum_7_near_theory():
    p = dice_sum_prob(target=7, n=40_000, seed=1)
    assert abs(p - 6 / 36) < 0.02


def test_at_least_one_six_near_theory():
    p = at_least_one_six(rolls=10, trials=20_000, seed=1)
    theory = 1 - (5 / 6) ** 10
    assert abs(p - theory) < 0.03


def test_discrete_rv_mean_near_expected():
    # E[X] = 1*0.25 + 2*0.35 + 3*0.40 = 2.15
    mean, var, std = discrete_rv_moments(n=50_000, seed=1)
    assert abs(mean - 2.15) < 0.05
    assert std ** 2 == var or abs(std ** 2 - var) < 1e-6
