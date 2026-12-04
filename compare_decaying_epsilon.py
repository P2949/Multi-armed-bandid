import numpy as np

from bandit import run_experiment

RUNS = 100

# fixed epsilon config.
FIXED_EPSILON = 0.1

# decaying epsilon config.
INITIAL_EPSILON = 0.5
MIN_EPSILON = 0.01
DECAY_RATE = 0.9995

def evaluate(decaying):
    results = []

    for seed in range(RUNS):
        if decaying:
            data = run_experiment(
                seed=seed,
                progress=False,
                epsilon=INITIAL_EPSILON,
                epsilon_min=MIN_EPSILON,
                decay_rate=DECAY_RATE,
                random_ties=True,
            )
        else:
            data = run_experiment(
                seed=seed,
                progress=False,
                epsilon=FIXED_EPSILON,
                epsilon_min=None,
                random_ties=True,
            )

        probs = np.asarray(data["probs"])
        actions = np.asarray(data["actions"])
        rewards = np.asarray(data["rewards"])

        optimal = probs[actions] == probs.max()
        regret = probs.max() - probs[actions]

        results.append(
            [
                rewards.sum(),
                rewards.mean() * 100,
                optimal.mean() * 100,
                regret.sum(),
            ]
        )

    return np.asarray(results)


fixed = evaluate(decaying=False)
decaying = evaluate(decaying=True)

print("DECAYING EPSILON COMPARISON")
print("=" * 72)
print(f"Independent environments: {RUNS}")
print(f"Seeds: 0-{RUNS - 1}")
print("Decision steps per run: 10000")
print(f"Fixed epsilon: {FIXED_EPSILON}")
print(f"Initial epsilon: {INITIAL_EPSILON}")
print(f"Minimum epsilon: {MIN_EPSILON}")
print(f"Decay rate: {DECAY_RATE}")
print()

print(
    f"{'Metric':<25}"
    f"{'Fixed':>15}"
    f"{'Decaying':>15}"
    f"{'Difference':>15}"
)
print("-" * 72)

metrics = [
    "Total reward",
    "Success rate (%)",
    "Optimal action (%)",
    "Pseudo-regret",
]

for i, metric in enumerate(metrics):
    before = fixed[:, i].mean()
    after = decaying[:, i].mean()

    print(
        f"{metric:<25}"
        f"{before:>15.4f}"
        f"{after:>15.4f}"
        f"{after - before:>+15.4f}"
    )

print()
print("Run-level reward comparison")
print("-" * 72)

differences = decaying[:, 0] - fixed[:, 0]

print(f"Decaying wins: {np.sum(differences > 0)}")
print(f"Fixed wins:    {np.sum(differences < 0)}")
print(f"Ties:          {np.sum(differences == 0)}")