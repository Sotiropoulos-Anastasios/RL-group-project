# Results folder map

`dialop/results/` holds the saved outputs of the **locally run** notebooks. Each run writes a new timestamped
subfolder, so earlier runs are never overwritten. The final experiments in `experiments/` ran on Kaggle and
saved to `/kaggle/working`. Those outputs are not committed. Their final tables and figures appear in the
executed notebooks themselves.

| Folder | Produced by | Main contents |
|---|---|---|
| `phase1/` | `01_dialop_environment` | `baseline_results.csv`, `baseline_plot.png`: non-learning baselines on the original game |
| `phase2a/` | `03_episode_management` | `episode_summary.csv`, `reward_trace.png`, `baseline_recheck.csv`, `trajectories_researcher_only.jsonl`, `run_metadata.json` |
| `phase2b/` | `04_conflicting_objectives` | conflict rate, Pareto frontier, α sensitivity, decision regret, scenario sweep (CSV + PNG) |
| `phase2c/<run>/` | `05_human_centered_rewards` | quality–fairness frontier, β sensitivity, scenario sweep |
| `phase3a/<run>/` | `06_llm_interaction_baseline` | frozen-LLM communication baseline: episode summaries and plots |
| `phase3c_communication/<run>/` | `06c_llm_communication_solver` | communication gain, fact audits, proposal audits, private-observation plots |
| `phase3d_shared_goals/<run>/` | `06d_shared_goals_batch` | multi-scenario shared-goal results, LLM vs solver receivers |
| `phase07_bargaining/<run>/` | `07_solver_assisted_negotiation` | bargaining v1 development results |
| `phase07b_bargaining_interface/<run>/` | `07b_…_fixed` | results with the corrected interface |
| `phase07c_receiver/<run>/` | `07c_receiver_negotiation` | trainable-receiver baselines, GRPO-readiness groups |
| `phase07d_reciprocal/<run>/` | `07d_reciprocal_negotiation` | reciprocal negotiation results |
| `phase07d_interface_fixed/<run>/` | `07d_…_interface_fixed` | same, after the interface fix |
| `phase07e_terminal_acceptance/<run>/` | `07e_terminal_acceptance_negotiation` | final-protocol baselines. `worlds.jsonl` contains the reference worlds (seed 75 is used in tests) |
| `phase08_grpo/<run>/` | `08` / `08b` | `configuration.json`, `contexts.jsonl`, preflight groups and rollouts, `optimizer_steps.jsonl`. `rule_welfare_20261207_231800_600952/receiver_adapter/` holds a trained QLoRA receiver adapter (8.7 MB) with its tokenizer files, loadable with `peft` on top of `Qwen/Qwen2.5-1.5B-Instruct` |

## Common files

| File | Meaning |
|---|---|
| `run_metadata.json` / `configuration.json` | All settings of the run (seeds, sizes, reward weights, model id), for reproducibility |
| `episode_summary.csv` | One row per episode: outcome, Q, F, U1, U2, rewards |
| `aggregate.csv` / `*_summary.csv` | Mean (± SE) per policy or condition |
| `*paired_differences*.csv` | Per-world paired differences between two policies (e.g. GRPO minus pretrained) |
| `*.jsonl` | Full trajectories / prompts. These may contain private observations and are for the researcher only |
| `*.png` | Figures used in the report |

`dialop/notebooks/dialop_heatmaps.png` is a figure produced in the notebooks folder.
