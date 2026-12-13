import numpy as np
import pytest

from bandit import Agent, Environment, run_experiment


def test_impossible_reward():
    env = Environment(1, [0.0])

    assert all(env.step(0) == 0 for _ in range(100))


def test_guaranteed_reward():
    env = Environment(1, [1.0])

    assert all(env.step(0) == 1 for _ in range(100))


def test_agent_initialisation():
    agent = Agent(10)

    assert agent.epsilon == 0.1
    assert agent.Q == [0] * 10
    assert agent.n == [0] * 10


def test_incremental_sample_average():
    agent = Agent(1)

    for reward in [1, 0, 1, 1, 0]:
        agent.Q_value(0, reward)

    assert agent.n[0] == 5
    assert agent.Q[0] == pytest.approx(0.6)


def test_only_selected_arm_is_updated():
    agent = Agent(3)

    agent.Q_value(1, 1)

    assert agent.Q == [0, 1, 0]
    assert agent.n == [0, 1, 0]


def test_pure_exploitation():
    agent = Agent(3, epsilon=0.0)
    agent.Q = [0.2, 0.9, 0.5]

    assert all(agent.act() == 1 for _ in range(100))


def test_pure_exploration():
    np.random.seed(0)

    agent = Agent(3, epsilon=1.0)

    actions = [agent.act() for _ in range(1000)]
    counts = np.bincount(actions, minlength=3)

    assert set(actions) == {0, 1, 2}
    assert np.all(np.abs(counts / 1000 - 1 / 3) < 0.05)


def test_reproducibility():
    a = run_experiment(seed=0, progress=False)
    b = run_experiment(seed=0, progress=False)

    assert a["probs"] == b["probs"]
    assert a["actions"] == b["actions"]
    assert a["rewards"] == b["rewards"]
    assert a["agent"].Q == b["agent"].Q
    assert a["agent"].n == b["agent"].n


def test_different_seeds():
    a = run_experiment(seed=0, progress=False)
    b = run_experiment(seed=1, progress=False)

    assert a["probs"] != b["probs"]


def test_configurable_experiment():
    data = run_experiment(
        seed=0,
        nbr_bandits=5,
        episodes=100,
        epsilon=0.2,
        progress=False,
    )

    assert len(data["probs"]) == 5
    assert len(data["actions"]) == 100
    assert len(data["rewards"]) == 100
    assert data["agent"].epsilon == 0.2


def test_experiment_invariants():
    data = run_experiment(
        seed=0,
        episodes=1000,
        progress=False,
    )

    agent = data["agent"]
    actions = np.asarray(data["actions"])
    rewards = np.asarray(data["rewards"])

    assert sum(agent.n) == 1000
    assert len(actions) == len(rewards) == 1000

    assert np.all(actions >= 0)
    assert np.all(actions < len(data["probs"]))

    assert set(rewards).issubset({0, 1})

    for arm in range(len(data["probs"])):
        selected_rewards = rewards[actions == arm]

        assert agent.n[arm] == len(selected_rewards)

        if len(selected_rewards):
            assert agent.Q[arm] == pytest.approx(selected_rewards.mean())
        else:
            assert agent.Q[arm] == 0


def test_original_seeded_baseline():
    data = run_experiment(
        seed=0,
        progress=False,
        random_ties=False,
    )

    probs = np.asarray(data["probs"])
    actions = np.asarray(data["actions"])
    rewards = np.asarray(data["rewards"])

    optimal = probs[actions] == probs.max()
    regret = probs.max() - probs[actions]

    assert rewards.sum() == 8165
    assert optimal.sum() == 9105
    assert regret.sum() == pytest.approx(306.042544, abs=1e-6)


def test_legacy_tie_breaking():
    agent = Agent(
        3,
        epsilon=0.0,
        random_ties=False,
    )

    agent.Q = [0.9, 0.9, 0.2]

    assert all(agent.act() == 0 for _ in range(100))


def test_random_tie_breaking():
    np.random.seed(0)

    agent = Agent(
        3,
        epsilon=0.0,
        random_ties=True,
    )

    agent.Q = [0.9, 0.9, 0.2]

    actions = [agent.act() for _ in range(1000)]

    assert set(actions) == {0, 1}

    counts = np.bincount(actions, minlength=3)

    assert abs(counts[0] / 1000 - 0.5) < 0.05
    assert abs(counts[1] / 1000 - 0.5) < 0.05
    assert counts[2] == 0


def test_unbiased_initial_selection():
    np.random.seed(0)

    agent = Agent(10, epsilon=0.1)

    actions = [agent.act() for _ in range(10000)]

    counts = np.bincount(actions, minlength=10)

    assert np.all(np.abs(counts / 10000 - 0.1) < 0.02)


def test_corrected_seeded_baseline():
    data = run_experiment(
        seed=0,
        progress=False,
        random_ties=True,
    )

    probs = np.asarray(data["probs"])
    actions = np.asarray(data["actions"])
    rewards = np.asarray(data["rewards"])

    optimal = probs[actions] == probs.max()
    regret = probs.max() - probs[actions]

    assert rewards.sum() == 8028
    assert optimal.sum() == 7405
    assert regret.sum() == pytest.approx(457.183638, abs=1e-6, rel=0)


def test_epsilon_min_defaults_to_initial_epsilon():
    agent = Agent(nbr_action=10, epsilon=0.1, epsilon_min=None)

    assert agent.epsilon_min == 0.1


def test_decaying_epsilon_has_lower_minimum():
    agent = Agent(nbr_action=10, epsilon=0.5, epsilon_min=0.01, decay_rate=0.9995)

    assert agent.epsilon == 0.5
    assert agent.epsilon_min == 0.01


def test_epsilon_decay_schedule():
    agent = Agent(
        2,
        epsilon=0.8,
        epsilon_min=0.1,
        decay_rate=0.5,
    )

    for expected in [0.8, 0.4, 0.2, 0.1, 0.1]:
        assert agent.current_epsilon == pytest.approx(expected)
        agent.act()

    assert agent.steps == 5


def test_act_uses_decaying_epsilon(monkeypatch):
    agent = Agent(
        2,
        epsilon=0.8,
        epsilon_min=0.1,
        decay_rate=0.5,
    )

    agent.Q = [1.0, 0.0]

    monkeypatch.setattr(np.random, "random", lambda: 0.3)
    monkeypatch.setattr(np.random, "randint", lambda *args: 1)

    assert [agent.act() for _ in range(5)] == [1, 1, 0, 0, 0]


def test_fixed_epsilon_remains_constant():
    agent = Agent(2, epsilon=0.1)

    for _ in range(100):
        assert agent.current_epsilon == pytest.approx(0.1)
        agent.act()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": -0.1},
        {"epsilon": 1.1},
        {"epsilon_min": -0.1},
        {"epsilon": 0.1, "epsilon_min": 0.5},
        {"decay_rate": 0},
        {"decay_rate": 1.1},
        {"epsilon": float("nan")},
    ],
)
def test_invalid_epsilon_configuration(kwargs):
    with pytest.raises(ValueError):
        Agent(10, **kwargs)


def test_split_rng_reproducibility():
    kwargs = {
        "seed": 42,
        "episodes": 1000,
        "epsilon": 0.5,
        "epsilon_min": 0.01,
        "decay_rate": 0.9995,
        "split_rng": True,
        "progress": False,
    }

    a = run_experiment(**kwargs)
    b = run_experiment(**kwargs)

    assert a["probs"] == b["probs"]
    assert a["actions"] == b["actions"]
    assert a["rewards"] == b["rewards"]
    assert a["agent"].Q == b["agent"].Q


def test_policies_receive_matching_environments():
    fixed = run_experiment(
        seed=42,
        episodes=100,
        split_rng=True,
        progress=False,
    )

    decaying = run_experiment(
        seed=42,
        episodes=100,
        epsilon=0.5,
        epsilon_min=0.01,
        split_rng=True,
        progress=False,
    )

    assert fixed["probs"] == decaying["probs"]


def test_reward_rng_is_independent():
    reward_a = np.random.default_rng(42)
    reward_b = np.random.default_rng(42)
    policy = np.random.default_rng(43)

    a = Environment(1, [0.5], rng=reward_a)
    b = Environment(1, [0.5], rng=reward_b)

    agent = Agent(2, rng=policy)

    for _ in range(100):
        agent.act()
        assert a.step(0) == b.step(0)
