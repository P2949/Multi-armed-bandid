from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUTPUT = Path("presentation")
OUTPUT.mkdir(exist_ok=True)

COMPARISONS = [
    (
        "optimal_action",
        "Incorrect optimal-action metric",
        """acc_rewards.append(
    sum(actions[:i]) / i
)""",
        """optimal_actions = probs[actions] == probs.max()

optimal_rate = (
    100 * np.cumsum(optimal_actions) / steps
)""",
    ),
    (
        "random_seeding",
        "Incomplete random seeding",
        """np.random.seed(0)""",
        """random.seed(seed)
np.random.seed(seed)""",
    ),
    (
        "action_selection",
        "Biased action selection",
        """return self.Q.index(max(self.Q))""",
        """max_q = max(self.Q)

best_actions = [
    action for action, q in enumerate(self.Q)
    if q == max_q
]

return int(np.random.choice(best_actions))""",
    ),
    (
        "evaluation_efficiency",
        "Inefficient evaluation calculations",
        """for i in range(episodes):
    if i == 0:
        acc_rewards.append(0)
    else:
        acc_rewards.append(
            sum(rewards[:i]) / i
        )""",
        """steps = np.arange(1, len(rewards) + 1)

average_rewards = np.cumsum(rewards) / steps""",
    ),
]


def draw_panel(ax, code, heading, background, foreground):
    ax.set_facecolor(background)
    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.text(
        0.035,
        0.90,
        heading,
        transform=ax.transAxes,
        fontsize=16,
        fontweight="bold",
        color=foreground,
        verticalalignment="top",
    )

    ax.text(
        0.035,
        0.72,
        code,
        transform=ax.transAxes,
        fontsize=13,
        fontfamily="monospace",
        color="#1e293b",
        verticalalignment="top",
        linespacing=1.5,
    )


def generate(comparisons, filename):
    heights = [
        max(
            len(original.splitlines()),
            len(corrected.splitlines()),
        ) * 0.35 + 1.5
        for _, _, original, corrected in comparisons
    ]

    fig, axes = plt.subplots(
        len(comparisons),
        2,
        figsize=(16, sum(heights)),
        squeeze=False,
        gridspec_kw={"height_ratios": heights},
        layout="constrained",
    )

    for row, (_, title, original, corrected) in enumerate(comparisons):
        draw_panel(
            axes[row, 0],
            original,
            "Original",
            "#fff1f2",
            "#b91c1c",
        )

        draw_panel(
            axes[row, 1],
            corrected,
            "Corrected",
            "#f0fdf4",
            "#15803d",
        )

        axes[row, 0].set_title(
            title,
            loc="left",
            fontsize=17,
            fontweight="bold",
            pad=12,
        )

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white",
    )

    plt.close(fig)


# Generate individual comparisons.
for comparison in COMPARISONS:
    generate([comparison], f"{comparison[0]}.png")

# Generate a combined comparison table.
generate(COMPARISONS, "all_comparisons.png")

print(f"Comparisons saved to {OUTPUT}/")