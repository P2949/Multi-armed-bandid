# Generating results:

record_results.py generates the report and saves the graphs to a directory.

How to use:

*python record_results.py SOURCE OUTPUT [SEED] [OPTIONS]*

| **Argument** | **Description** |
|---|---|
| SOURCE | Python simulation file (bandit.py) |
| OUTPUT | Directory where results will be saved |
| SEED | Environment seed (defaults to 0) |
| --epsilon | Initial exploration probability |
| --epsilon-min | Minimum exploration probability |
| --decay-rate | Exploration decay rate |

# Running tests:

Run *pytest -v*