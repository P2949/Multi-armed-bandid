from math import sqrt

import numpy as np
import pytest

from bandit import Agent, run_experiment


def test_ucb_initial_exploration():
    data = run_experiment(
        seed=42,
        nbr_bandits=10,
        episodes=10,
        epsilon=0,
        bonus_c=sqrt(2),
        split_rng=True,
        progress=False,
    )
    assert sorted(data["actions"]) == list(range(10))
    assert data["agent"].n == [1] * 10


def test_ucb_score_calculation():
    agent = Agent(3, epsilon=0, bonus_c=sqrt(2))
    agent.steps = 100
    agent.n = [80, 15, 5]
    agent.Q = [0.8, 0.65, 0.5]
    assert agent.scores() == pytest.approx(
        [
            0.8 + np.sqrt(2 * np.log(100) / 80),
            0.65 + np.sqrt(2 * np.log(100) / 15),
            0.5 + np.sqrt(2 * np.log(100) / 5),
        ]
    )


def test_ucb_prefers_underexplored_arm():
    agent = Agent(3, epsilon=0, bonus_c=sqrt(2))
    agent.steps = 100
    agent.n = [80, 15, 5]
    agent.Q = [0.8, 0.65, 0.5]
    assert agent.act() == 2
    assert agent.steps == 101


@pytest.mark.parametrize("split_rng", [False, True])
def test_zero_bonus_preserves_epsilon_greedy(split_rng):
    kwargs = dict(seed=0, episodes=10000, split_rng=split_rng, progress=False)
    original = run_experiment(**kwargs)
    zero = run_experiment(**kwargs, bonus_c=0.0)
    assert original["actions"] == zero["actions"]
    assert original["rewards"] == zero["rewards"]
    if not split_rng:
        assert sum(zero["rewards"]) == 8028


@pytest.mark.parametrize("bonus_c", [-1.0, float("inf"), float("nan")])
def test_invalid_bonus(bonus_c):
    with pytest.raises(ValueError):
        Agent(10, epsilon=0, bonus_c=bonus_c)


def test_ucb_rejects_random_exploration():
    with pytest.raises(ValueError):
        Agent(10, epsilon=0.1, bonus_c=1.0)


def test_ucb_reproducibility():
    kwargs = dict(
        seed=42,
        episodes=1000,
        epsilon=0,
        bonus_c=0.5,
        split_rng=True,
        progress=False,
    )
    a = run_experiment(**kwargs)
    b = run_experiment(**kwargs)
    assert a["actions"] == b["actions"]
    assert a["rewards"] == b["rewards"]
    assert a["agent"].Q == b["agent"].Q
    assert a["bonus_c"] == 0.5
    assert sum(a["agent"].n) == 1000


def test_ucb_matched_environment():
    kwargs = dict(seed=42, episodes=1000, split_rng=True, progress=False)
    fixed = run_experiment(**kwargs)
    ucb = run_experiment(**kwargs, epsilon=0, bonus_c=1.0)
    assert fixed["probs"] == ucb["probs"]
    assert fixed["env"].rng.random() == ucb["env"].rng.random()
