# Phase 2A — Episode management

## Setup

Extract the contents of the ZIP directly into the **outer** DialOp repository (the folder containing `README.md`, `dialop/`, `notebooks/` and `tests/`). Do not extract into a nested directory. This adds four new files plus this guide and does not replace the Phase 1B files.

```cmd
conda activate dialop-rl
cd /d C:\Users\anest\RL_Project\dialop
git status
git switch -c phase2a-episode-management
```

If the branch already exists, use `git switch phase2a-episode-management`. Use the existing environment; no additional dependencies are needed beyond Phase 1.

Open `notebooks/03_episode_management.ipynb` in VS Code, select `dialop-rl`, restart the kernel, and execute cells from top to bottom. Keep the module `prosocial_rl/episode.py` open next to the notebook to inspect implementation details. The optional baseline check runs by default if the original CSV is present; set `RUN_BASELINE_CHECK = False` to skip it on routine reruns.

## Files

- `prosocial_rl/__init__.py`: package marker.
- `prosocial_rl/episode.py`: reusable controller, agent view, action records and rollout function.
- `tests/test_episode_management.py`: ten tests of the new controller.
- `notebooks/03_episode_management.ipynb`: explanations, scripted demonstrations, export, optional baseline comparison, and both test suites.

## Run the tests from CMD

```cmd
python -m unittest discover -s tests -p test_optimization_phase1b.py -v
python -m unittest discover -s tests -p test_episode_management.py -v
```

Expected: ten passing tests per command. The source and notebook demonstration cells were verified on an isolated reconstruction of the user's uploaded optimization files with the Phase 1B patch applied. The original baseline CSV was not available there, so the 100-row comparison remains to be run locally.

## Design decisions

- Count all attempted text actions, including invalid ones. Unexpected environment failures abort rather than being mistaken for policy errors; non-text returns and exceptions from Python policy functions are programming errors.
- The default external budget is 30 attempts across both players, not 30 per player. A valid acceptance on the final attempt wins over timeout.
- No automatic acceptance. Unsuccessful episodes receive zero task return, with no assignment score. No fairness, preference or cooperation reward is added.
- Policies see only their own accumulated observation, public names, rules, legal action types and remaining budget. This is interface separation, not a sandbox for arbitrary Python code.
- `results/phase2a/` contains the notebook's own output files, which are replaced on rerun. The JSONL contains private observations; do not send the whole trace to an agent. The original `results/phase1/` is read-only for this notebook.
- The controller supports fresh seeded synthetic scenarios only, not saved-state restoration or parallel rollouts. No LLM training is implemented.

References: https://github.com/microsoft/dialop and https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/ .
