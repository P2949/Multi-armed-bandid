import argparse
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t
from tqdm import tqdm

from bandit import run_experiment


OUTPUT = Path("results/decaying-epsilon")

ARMS = 10
EPISODES = 10000

TUNING_SEEDS = range(100)
FINAL_SEEDS = range(1000, 1500)

BASELINE = (0.1, 0.1, 1.0)
ORIGINAL_DECAY = (0.5, 0.01, 0.9995)

METRICS = [
    "total_reward",
    "average_reward",
    "optimal_action_rate",
    "pseudo_regret",
]

CHECKPOINTS = np.array(sorted({1, *range(100, EPISODES + 1, 100), EPISODES}))


def evaluate(name, config, seeds, save_curves=False):
    epsilon, minimum, decay = config

    rows = []
    curves = []

    for seed in seeds:
        data = run_experiment(
            seed=seed,
            nbr_bandits=ARMS,
            episodes=EPISODES,
            epsilon=epsilon,
            epsilon_min=minimum,
            decay_rate=decay,
            random_ties=True,
            split_rng=True,
            progress=False,
        )

        probs = np.asarray(data["probs"])
        actions = np.asarray(data["actions"])
        rewards = np.asarray(data["rewards"])

        optimal = probs[actions] == probs.max()
        regret = probs.max() - probs[actions]

        rows.append(
            {
                "policy": name,
                "seed": seed,
                "arms": ARMS,
                "episodes": EPISODES,
                "epsilon": epsilon,
                "epsilon_min": minimum,
                "decay_rate": decay,
                "random_ties": True,
                "split_rng": True,
                "total_reward": rewards.sum(),
                "average_reward": rewards.mean(),
                "optimal_action_rate": optimal.mean(),
                "pseudo_regret": regret.sum(),
            }
        )

        if save_curves:
            indices = CHECKPOINTS - 1

            curves.append(
                [
                    np.cumsum(rewards)[indices] / CHECKPOINTS,
                    np.cumsum(optimal)[indices] / CHECKPOINTS,
                    np.cumsum(regret)[indices],
                ]
            )

    return pd.DataFrame(rows), np.asarray(curves)


def confidence_interval(values):
    values = np.asarray(values)
    n = len(values)

    mean = values.mean(axis=0)

    margin = t.ppf(0.975, n - 1) * values.std(axis=0, ddof=1) / np.sqrt(n)

    return mean, mean - margin, mean + margin


def tune():
    output = OUTPUT / "tuning"
    output.mkdir(parents=True, exist_ok=False)

    configs = {
        f"fixed-{epsilon}": (epsilon, epsilon, 1.0)
        for epsilon in [0.01, 0.05, 0.1, 0.2, 0.5]
    }

    for initial, minimum, decay in product(
        [0.1, 0.5, 1.0],
        [0.001, 0.01, 0.05],
        [0.999, 0.9995, 0.9999],
    ):
        configs[f"decay-{initial}-{minimum}-{decay}"] = (
            initial,
            minimum,
            decay,
        )

    results = []

    for name, config in tqdm(configs.items()):
        runs, _ = evaluate(name, config, TUNING_SEEDS)
        results.append(runs)

    runs = pd.concat(results, ignore_index=True)
    runs.to_csv(output / "runs.csv", index=False)

    ranking = (
        runs.groupby(
            ["policy", "epsilon", "epsilon_min", "decay_rate"],
            as_index=False,
        )
        .agg(
            mean_reward=("total_reward", "mean"),
            mean_optimal_rate=("optimal_action_rate", "mean"),
            mean_regret=("pseudo_regret", "mean"),
            std_regret=("pseudo_regret", "std"),
        )
        .sort_values(
            ["mean_regret", "mean_reward", "std_regret", "policy"],
            ascending=[True, False, True, True],
        )
    )

    ranking.to_csv(output / "ranking.csv", index=False)

    print(ranking.to_string(index=False))


def final():
    ranking = pd.read_csv(OUTPUT / "tuning/ranking.csv")

    fields = ["epsilon", "epsilon_min", "decay_rate"]

    best_fixed = tuple(
        ranking[ranking["policy"].str.startswith("fixed-")].iloc[0][fields]
    )

    best_decay = tuple(
        ranking[ranking["policy"].str.startswith("decay-")].iloc[0][fields]
    )

    configs = {
        "fixed-baseline": BASELINE,
        "decaying-tuned": best_decay,
    }

    if best_fixed != BASELINE:
        configs["fixed-tuned"] = best_fixed

    if best_decay != ORIGINAL_DECAY:
        configs["decaying-original"] = ORIGINAL_DECAY

    output = OUTPUT / "final"
    output.mkdir(parents=True, exist_ok=False)

    results = []
    all_curves = {}

    for name, config in tqdm(configs.items()):
        runs, curves = evaluate(name, config, FINAL_SEEDS, save_curves=True)

        results.append(runs)
        all_curves[name] = curves

    runs = pd.concat(results, ignore_index=True)
    runs.to_csv(output / "runs.csv", index=False)

    summary = runs.groupby("policy")[METRICS].agg(["mean", "std"])

    summary.to_csv(output / "summary.csv")

    comparisons = []

    for baseline_name in configs:
        if not baseline_name.startswith("fixed-"):
            continue

        baseline = runs[runs["policy"] == baseline_name].set_index("seed").sort_index()

        for candidate_name in configs:
            if not candidate_name.startswith("decaying-"):
                continue

            candidate = (
                runs[runs["policy"] == candidate_name].set_index("seed").sort_index()
            )

            assert baseline.index.equals(candidate.index)

            for metric in METRICS:
                difference = candidate[metric] - baseline[metric]

                if metric == "pseudo_regret":
                    difference = -difference

                mean, low, high = confidence_interval(difference)

                comparisons.append(
                    {
                        "baseline": baseline_name,
                        "candidate": candidate_name,
                        "metric": metric,
                        "mean_difference": mean,
                        "ci_low": low,
                        "ci_high": high,
                        "wins": int((difference > 0).sum()),
                        "losses": int((difference < 0).sum()),
                        "ties": int((difference == 0).sum()),
                    }
                )

    paired = pd.DataFrame(comparisons)
    paired.to_csv(output / "paired_comparisons.csv", index=False)

    report = (
        "CONFIGURATIONS\n"
        + "\n".join(f"{k}: {v}" for k, v in configs.items())
        + "\n\nPERFORMANCE\n"
        + summary.to_string()
        + "\n\nPAIRED COMPARISONS\n"
        + paired.to_string(index=False)
        + "\n"
    )

    report = "\n".join(line.rstrip() for line in report.splitlines()) + "\n"
    (output / "comparison.txt").write_text(report)
    print(report)

    plots = [
        ("average_reward", "Mean cumulative average reward"),
        ("optimal_action", "Mean cumulative optimal-action rate"),
        ("cumulative_regret", "Mean cumulative pseudo-regret"),
    ]

    for i, (filename, ylabel) in enumerate(plots):
        fig, ax = plt.subplots(figsize=(10, 6))

        for name, curves in all_curves.items():
            mean, low, high = confidence_interval(curves[:, i, :])

            ax.plot(CHECKPOINTS, mean, label=name)
            ax.fill_between(
                CHECKPOINTS,
                low,
                high,
                alpha=0.15,
            )

        ax.set_xlabel("Decision step")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend()
        fig.tight_layout()

        fig.savefig(output / f"{filename}.png", dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "final"])
    args = parser.parse_args()

    if args.stage == "tune":
        tune()
    else:
        final()


if __name__ == "__main__":
    main()
