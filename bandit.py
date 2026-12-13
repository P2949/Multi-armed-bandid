# Adapted from Salim Benhamadi's epsilon-greedy bandit implementation.
# Original implementation licensed under Apache-2.0.
# Modified by the university project group.

import random
from math import log, sqrt

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


# Default experiment configuration
SEED = 0
EPISODES = 10000

NBR_BANDITS = 10
EPSILON = 0.1
EPSILON_MIN = None
# decay rate close to one gives us slow decay.
# whereas a smaller rate would give us faster decay.
DECAY_RATE = 0.9995
BONUS_C = 0.0


class Environment:
    def __init__(self, nbr_bandits, probs, rng=None):
        self.probs = probs
        self.nbr_bandits = nbr_bandits
        self.rng = np.random if rng is None else rng

    def step(self, action):
        return int(self.rng.random() < self.probs[action])

    def print_bandits(self):
        for i in range(self.nbr_bandits):
            print(f"Bandit #{i} = {self.probs[i] * 100}% success rate")


class Agent:
    def __init__(
        self,
        nbr_action,
        epsilon=EPSILON,
        random_ties=True,
        epsilon_min=EPSILON_MIN,
        decay_rate=DECAY_RATE,
        rng=None,
        bonus_c=BONUS_C,
    ):
        self.nbr_action = nbr_action

        self.epsilon = epsilon
        # if epsilon min is None then epsilon min will just be epsilon
        self.epsilon_min = epsilon if epsilon_min is None else epsilon_min
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")

        if not 0 <= self.epsilon_min <= self.epsilon:
            raise ValueError("epsilon_min must be between 0 and epsilon")

        if not 0 < decay_rate <= 1:
            raise ValueError("decay_rate must be greater than 0 and at most 1")
        if not np.isfinite(bonus_c) or bonus_c < 0:
            raise ValueError("bonus_c must be finite and non-negative")
        if bonus_c > 0 and epsilon != 0:
            raise ValueError("UCB requires epsilon=0")
        self.bonus_c = bonus_c
        self.decay_rate = decay_rate
        self.steps = 0

        self.random_ties = random_ties

        self.n = [0] * nbr_action
        self.Q = [0] * nbr_action
        self.rng = np.random if rng is None else rng

    @property
    def current_epsilon(self):
        return max(
            self.epsilon_min,
            self.epsilon * self.decay_rate**self.steps,
        )

    def Q_value(self, action, reward):
        self.n[action] += 1
        self.Q[action] += (1.0 / self.n[action]) * (reward - self.Q[action])

    def scores(self):
        """UCB scores (Sutton & Barto, Section 2.7)."""
        if self.bonus_c == 0:
            return self.Q

        log_t = log(max(self.steps, 1))
        return [
            float("inf") if n == 0 else q + self.bonus_c * sqrt(log_t / n)
            for q, n in zip(self.Q, self.n)
        ]

    def act(self):
        # calculating current exploration probability.
        # will never go below min.
        current_epsilon = self.current_epsilon

        self.steps += 1

        # explore.
        if self.bonus_c == 0 and self.rng.random() < current_epsilon:
            if self.rng is np.random:
                return np.random.randint(self.nbr_action)

            return int(self.rng.integers(self.nbr_action))
        # Greedy or UCB selection.
        else:
            scores = self.scores()
            max_score = max(scores)

            if not self.random_ties:
                return scores.index(max_score)

            best_actions = [
                action for action, score in enumerate(scores) if score == max_score
            ]

            if len(best_actions) == 1:
                return best_actions[0]

            return int(self.rng.choice(best_actions))


def run_experiment(
    seed=SEED,
    nbr_bandits=NBR_BANDITS,
    episodes=EPISODES,
    epsilon=EPSILON,
    progress=True,
    random_ties=True,
    epsilon_min=EPSILON_MIN,
    decay_rate=DECAY_RATE,
    split_rng=False,
    bonus_c=BONUS_C,
):
    if split_rng:
        environment_rng = random.Random(seed)

        reward_seed, policy_seed = np.random.SeedSequence(seed).spawn(2)

        reward_rng = np.random.default_rng(reward_seed)
        policy_rng = np.random.default_rng(policy_seed)

        probs = [environment_rng.random() for _ in range(nbr_bandits)]
    else:
        random.seed(seed)
        np.random.seed(seed)

        probs = [random.random() for _ in range(nbr_bandits)]

        reward_rng = None
        policy_rng = None

    env = Environment(nbr_bandits, probs, rng=reward_rng)
    agent = Agent(
        nbr_bandits,
        epsilon,
        random_ties=random_ties,
        epsilon_min=epsilon_min,
        decay_rate=decay_rate,
        rng=policy_rng,
        bonus_c=bonus_c,
    )

    actions = []
    rewards = []

    for _ in tqdm(range(episodes), disable=not progress):
        action = agent.act()
        reward = env.step(action)

        agent.Q_value(action, reward)

        actions.append(action)
        rewards.append(reward)

    return {
        "seed": seed,
        "episodes": episodes,
        "nbr_bandits": nbr_bandits,
        "epsilon": epsilon,
        "epsilon_min": agent.epsilon_min,  # if epsilon_min is None we want to return the agents epsilon min which will just be its epsilon.
        "decay_rate": decay_rate,
        "env": env,
        "agent": agent,
        "probs": probs,
        "actions": actions,
        "rewards": rewards,
        "split_rng": split_rng,
        "bonus_c": bonus_c,
    }


def plot_results(data):
    plt.style.use("fivethirtyeight")

    agent = data["agent"]
    probs = np.asarray(data["probs"])
    actions = np.asarray(data["actions"])
    rewards = np.asarray(data["rewards"])

    steps = np.arange(1, len(rewards) + 1)

    # Action distribution
    counts = pd.Series(actions).value_counts()

    _, ax = plt.subplots(figsize=(20, 10))

    counts.plot(kind="barh", ax=ax)

    for index, value in enumerate(counts):
        ax.text(value, index, str(value))

    ax.set_title("Action Distribution")
    ax.set_xlabel("Number of Selections")
    ax.set_ylabel("Bandit")

    # Estimated versus expected rewards
    df = pd.DataFrame(
        {
            "The Estimated Rewards Qt(a)": agent.Q,
            "The Expected Rewards Q*(a)": probs,
        }
    )

    df.plot(kind="bar", figsize=(20, 10))
    plt.title("Estimated vs Expected Rewards")
    plt.xlabel("Bandits")
    plt.ylabel("Success Probability")

    # Cumulative average reward
    average_rewards = np.cumsum(rewards) / steps

    df = pd.DataFrame(
        {
            "steps": steps,
            "Average Rewards": average_rewards,
        }
    )

    df.plot(
        x="steps",
        y="Average Rewards",
        figsize=(20, 10),
    )

    plt.title("Average Rewards per step")
    plt.xlabel("Steps")
    plt.ylabel("Average Rewards")

    # Cumulative optimal-action percentage
    optimal_actions = probs[actions] == probs.max()

    optimal_rate = 100 * np.cumsum(optimal_actions) / steps

    df = pd.DataFrame(
        {
            "steps": steps,
            "% Optimal Action": optimal_rate,
        }
    )

    df.plot(
        x="steps",
        y="% Optimal Action",
        figsize=(20, 10),
    )

    plt.title("% Optimal Action per step")
    plt.xlabel("Steps")
    plt.ylabel("% Optimal Action")
    plt.ylim(0, 100)


def main():
    data = run_experiment()

    data["env"].print_bandits()

    print(f"Total rewards earned: {sum(data['rewards'])} out of {data['episodes']}")

    plot_results(data)
    plt.show()


if __name__ == "__main__":
    main()
