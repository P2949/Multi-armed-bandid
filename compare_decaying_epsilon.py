import argparse
from itertools import product
from math import sqrt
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
UCB_OUTPUT = Path("results/ucb")
UCB1_C = sqrt(2)
UCB_COEFFICIENTS = (0.1, 0.25, 0.5, 1.0, UCB1_C, 2.0)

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
    epsilon, minimum, decay = config[:3]
    bonus_c = config[3] if len(config) == 4 else 0.0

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
            bonus_c=bonus_c,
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
                **({"bonus_c": bonus_c} if len(config) == 4 else {}),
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

    write_final(configs, OUTPUT / "final")


def write_final(configs, output, *, ucb=False):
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

    if ucb:
        baseline_names = [name for name in configs if not name.startswith("ucb-")]
    else:
        baseline_names = [name for name in configs if name.startswith("fixed-")]
    candidate_prefix = "ucb-" if ucb else "decaying-"

    for baseline_name in baseline_names:
        baseline = runs[runs["policy"] == baseline_name].set_index("seed").sort_index()

        for candidate_name in configs:
            if not candidate_name.startswith(candidate_prefix):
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
        + ("(epsilon, epsilon_min, decay_rate, bonus_c)\n" if ucb else "")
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


def ucb_tune():
    output = UCB_OUTPUT / "tuning"
    output.mkdir(parents=True, exist_ok=False)

    results = []
    for c in tqdm(UCB_COEFFICIENTS):
        runs, _ = evaluate(f"ucb-{c:.16g}", (0.0, 0.0, 1.0, c), TUNING_SEEDS)
        results.append(runs)

    runs = pd.concat(results, ignore_index=True)
    runs.to_csv(output / "runs.csv", index=False)

    ranking = (
        runs.groupby(["policy", "bonus_c"], as_index=False)
        .agg(
            mean_reward=("total_reward", "mean"),
            mean_optimal_rate=("optimal_action_rate", "mean"),
            mean_regret=("pseudo_regret", "mean"),
            std_regret=("pseudo_regret", "std"),
        )
        .sort_values(
            ["mean_regret", "mean_reward", "std_regret", "bonus_c"],
            ascending=[True, False, True, True],
        )
    )
    ranking.to_csv(output / "ranking.csv", index=False)
    print(ranking.to_string(index=False))


def ucb_final():
    ranking = pd.read_csv(
        UCB_OUTPUT / "tuning/ranking.csv", float_precision="round_trip"
    )
    best_c = float(ranking.iloc[0]["bonus_c"])

    configs = {
        "fixed-baseline": (*BASELINE, 0.0),
        "fixed-tuned": (0.01, 0.01, 1.0, 0.0),
        "decaying-tuned": (0.1, 0.001, 0.999, 0.0),
        "ucb-standard": (0.0, 0.0, 1.0, UCB1_C),
    }
    if best_c != UCB1_C:
        configs["ucb-tuned"] = (0.0, 0.0, 1.0, best_c)
    else:
        # UCB1 was selected during tuning; evaluate it only once.
        configs["ucb-tuned"] = configs.pop("ucb-standard")

    write_final(configs, UCB_OUTPUT / "final", ucb=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "final", "ucb-tune", "ucb-final"])
    args = parser.parse_args()

    if args.stage == "tune":
        tune()
    elif args.stage == "final":
        final()
    elif args.stage == "ucb-tune":
        ucb_tune()
    else:
        ucb_final()


if __name__ == "__main__":
    main()
