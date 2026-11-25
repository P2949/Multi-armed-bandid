import numpy as np

from bandit import run_experiment


RUNS = 100


def evaluate(random_ties):
    results = []

    for seed in range(RUNS):
        data = run_experiment(
            seed=seed,
            progress=False,
            random_ties=random_ties,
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


original = evaluate(random_ties=False)
corrected = evaluate(random_ties=True)

print("TIE-BREAKING COMPARISON")
print("=" * 72)
print(f"Independent environments: {RUNS}")
print(f"Seeds: 0-{RUNS - 1}")
print("Decision steps per run: 10000")
print("Epsilon: 0.1")
print()

print(f"{'Metric':<25}{'Original':>15}{'Corrected':>15}{'Difference':>15}")
print("-" * 72)

metrics = [
    "Total reward",
    "Success rate (%)",
    "Optimal action (%)",
    "Pseudo-regret",
]

for i, metric in enumerate(metrics):
    before = original[:, i].mean()
    after = corrected[:, i].mean()

    print(f"{metric:<25}{before:>15.4f}{after:>15.4f}{after - before:>+15.4f}")

print()
print("Run-level reward comparison")
print("-" * 72)

differences = corrected[:, 0] - original[:, 0]

print(f"Corrected wins: {np.sum(differences > 0)}")
print(f"Original wins:  {np.sum(differences < 0)}")
print(f"Ties:           {np.sum(differences == 0)}")
