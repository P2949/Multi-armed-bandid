# Multi-Armed Bandit

University machine learning project investigating improvements to epsilon-greedy action selection.

## Original Implementation

Based on [Multi-Armed Bandits Using Greedy Policy](https://www.kaggle.com/code/salimhammadi07/multi-armed-bandits-using-greedy-policy/notebook) by salimhammadi07.
(The link seems to not work anymore, link will be kept for historical reasons, and the original code is preserved in this repo.)


The original implementation is preserved in `originalcode.py`.

## Development Environment

only if using nix or nixos.

```bash
nix develop
```

## Generating Individual Results

```bash
python3 record_results.py SOURCE OUTPUT [SEED] [OPTIONS]
```

| Argument | Description |
|---|---|
| SOURCE | Python simulation file |
| OUTPUT | Results directory |
| SEED | Random seed (default: 0) |
| --epsilon | Initial exploration probability |
| --epsilon-min | Minimum exploration probability |
| --decay-rate | Exponential decay rate |

## Comparative Experiments

### Tie-breaking correction

```bash
python3 compare_tie_breaking.py
```

### Decaying epsilon

Parameter tuning:

```bash
python3 compare_decaying_epsilon.py tune
```

Final evaluation:

```bash
python3 compare_decaying_epsilon.py final
```

Tuning evaluates 32 configurations across 100 environments (seeds 0–99).

Final evaluation compares selected configurations across 500 previously unused environments (seeds 1000–1499).

Configurations are ranked primarily by mean cumulative pseudo-regret.

Both decaying epsilon experiment stages use independent policy and reward random-number generators with matched environments.

Results are stored in `results/decaying-epsilon/`.

Move existing tuning and final output directories elsewhere before reproducing their respective experiments.

## Running Tests

```bash
python3 -m pytest -v
```
