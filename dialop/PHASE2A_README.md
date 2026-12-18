# Phase 2A: Episode management

Notes for the bounded two-agent episode controller used in `notebooks/03_episode_management.ipynb`.

## Files

- `prosocial_rl/__init__.py`: package marker.
- `prosocial_rl/episode.py`: the controller, agent view, action records and rollout function.
- `tests/test_episode_management.py`: ten tests for the controller.
- `notebooks/03_episode_management.ipynb`: scripted demonstrations, export, optional baseline comparison and both test suites.

## Running

Open the notebook from `notebooks/` and run all cells. The baseline check runs if `results/phase1/baseline_results.csv`
exists; set `RUN_BASELINE_CHECK = False` to skip it. To run the tests from `dialop/`:

```bash
python -m unittest discover -s tests -p test_optimization_phase1b.py -v
python -m unittest discover -s tests -p test_episode_management.py -v
```

## Design decisions

- Every attempted text action counts, including invalid ones. Unexpected environment errors abort the episode
  instead of being counted as policy mistakes.
- The default budget is 30 attempts shared by both players. A valid acceptance on the last attempt counts as a deal.
- There is no automatic acceptance. An episode without agreement gets zero task return and no assignment score.
  No fairness or cooperation reward is added at this stage.
- A policy only sees its own observation history, public names, the rules, legal action types and the remaining
  budget.
- `results/phase2a/` is overwritten on each run. The JSONL trace contains private observations, so it should not be
  given to an agent. `results/phase1/` is only read.
- Only fresh seeded scenarios are supported (no saved-state restore or parallel rollouts).

References: <https://github.com/microsoft/dialop>,
<https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/>
