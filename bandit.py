import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


# Default experiment configuration
SEED = 0
NBR_BANDITS = 10
EPISODES = 10000
EPSILON = 0.1


class Environment:
    def __init__(self, nbr_bandits, probs):
        self.probs = probs
        self.nbr_bandits = nbr_bandits

    def step(self, action):
        return int(np.random.random() < self.probs[action])

    def print_bandits(self):
        for i in range(self.nbr_bandits):
            print(f"Bandit #{i} = {self.probs[i] * 100}% success rate")


class Agent:
    def __init__(
        self,
        nbr_action,
        epsilon=EPSILON,
        random_ties=True,
    ):
        self.nbr_action = nbr_action
        self.epsilon = epsilon
        self.random_ties = random_ties
        self.n = [0] * nbr_action
        self.Q = [0] * nbr_action

    def Q_value(self, action, reward):
        self.n[action] += 1
        self.Q[action] += (1.0 / self.n[action]) * (reward - self.Q[action])

    def act(self):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.nbr_action)

        max_q = max(self.Q)

        if not self.random_ties:
            return self.Q.index(max_q)

        best_actions = [action for action, q in enumerate(self.Q) if q == max_q]

        if len(best_actions) == 1:
            return best_actions[0]

        return int(np.random.choice(best_actions))


def run_experiment(
    seed=SEED,
    nbr_bandits=NBR_BANDITS,
    episodes=EPISODES,
    epsilon=EPSILON,
    progress=True,
    random_ties=True,
):
    random.seed(seed)
    np.random.seed(seed)

    probs = [random.random() for _ in range(nbr_bandits)]

    env = Environment(nbr_bandits, probs)
    agent = Agent(
        nbr_bandits,
        epsilon,
        random_ties=random_ties,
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
        "env": env,
        "agent": agent,
        "probs": probs,
        "actions": actions,
        "rewards": rewards,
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
