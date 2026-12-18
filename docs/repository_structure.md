# Repository structure

```
RL-group-project/
├── README.md, environment.yml, requirements.txt, runtime_info.txt, .gitignore
├── demo/
│   ├── demo.py                       one negotiation from input to output (CPU)
│   └── sample_output.txt             recorded output
├── docs/                             this documentation
├── experiments/
│   ├── README.md                     report section → folder map, shared settings
│   ├── A_negotiation_grpo/           A1–A3 notebooks + README
│   ├── B_communication_grpo/         Python modules, notebooks 01–07, tests/, requirements.txt, README
│   ├── C_fixed_belief_partner/       C1 notebook, plot_benchmark_summary.py, README
│   └── reward_sensitivity/           RS1–RS4 notebooks + README
└── dialop/
    ├── dialop/                       original DialOp package (Microsoft, MIT), Phase 1B fixes applied
    │   ├── games/, envs/, apps/, prompts/
    │   ├── play.py, play_gpt3.py, evaluate.py, players.py, ...
    │   └── data.zip                  original human-human dialogues
    ├── prosocial_rl/episode.py       bounded two-agent episode controller (ours)
    ├── notebooks/                    development phases 01–09 (ours)
    ├── results/                      outputs of the development notebooks
    ├── tests/                        unittest suites (ours)
    ├── assets/                       original README figures
    ├── dialop_phase1b_fixes.patch    our patch to the original environment
    ├── PHASE2A_README.md             episode-controller design notes
    ├── requirements-phase1.txt, requirements-llm.txt   earlier per-phase environments
    └── pyproject.toml, setup.py, README.md, LICENSE, + Microsoft policy files (original)
```

## `dialop/dialop/`: original DialOp environment

The upstream package by Lin et al. (2024). We use the **optimization** game (reviewer–paper assignment). Our only
change is [`dialop_phase1b_fixes.patch`](../dialop/dialop_phase1b_fixes.patch), validated in notebook `02`:

- `envs/base_env.py`: multi-line messages are parsed correctly (`re.DOTALL`).
- `envs/optimization.py`: stepping a finished episode raises an error. Accept/reject messages must not carry
  extra text. Invalid actions are reported in `info` instead of crashing. Accepted deals return the normalised
  score.
- `games/optimization.py`: strict, case-insensitive parsing of `Proposal:` messages and related scoring fixes.
- `tests/test_optimization_phase1b.py`: tests for the above.

## `dialop/prosocial_rl/episode.py`: episode controller

| Name | Role |
|---|---|
| `AgentView` | Immutable view passed to a policy: own instructions and observation, public names, legal action types, remaining budget |
| `ActionRecord` | One attempted action with validity, error and reward |
| `Episode` | Seeded episode with a shared action budget (default 30 attempts); `reset`, `step`, `summary`, `trajectory` |
| `run_episode(episode, policies)` | Plays policies `{player: AgentView -> str}` to termination |

## `experiments/B_communication_grpo/`: game and learners

| Module | Contents |
|---|---|
| `comm_env.py` | 4×4 world generator, metrics, solver menu (port of the development notebooks; seed 75 gives the same world), multi-turn `NegotiationGame`, Gymnasium `NegotiationEnv` |
| `partners.py` | `RulePartner`, `EvidenceCounter`, `RandomAgent`, `PolicyAgent`, `baselines()` |
| `llm_task.py` | One-turn LLM message task and exhaustive enumeration |
| `pdf_task.py` | Three-turn protocol: `PDFAgent1`, `CONDITIONS`, disagreement cost, `Reply`, `build_prompt` / `parse_reply`, scripted receivers |
| `pdf_ppo.py` | MaskablePPO receiver runs |
| `llm_grpo.py` | Qwen 4-bit + LoRA loading, evaluation, minimal GRPO loop |
| `comm_grpo.py` | Changes that make communication learnable |

The A, C and reward-sensitivity notebooks are self-contained: each defines its world generator, solver, partner and
GRPO loop inline so it runs on Kaggle without uploading extra files.

## Where files moved from

The repository was reorganised to follow the report. History is preserved (`git log --follow <file>`).

| New location | Previous location |
|---|---|
| `experiments/A_negotiation_grpo/A1_P4_low_med_high_grpo_500.ipynb` | `dialop/notebooks/New_Anestis_rl-project.ipynb` |
| `experiments/A_negotiation_grpo/A2_P4_low_med_high_grpo_500_to_1000.ipynb` | `dialop/notebooks/Anestis-rl-project-grpo-1000-4th-problem-no-exact-values-sharing.ipynb` |
| `experiments/A_negotiation_grpo/A3_P3_exact_scores_grpo_1000.ipynb` | `dialop/notebooks/Anestis-rl-project-grpo-1000-3rd-problem-exact-values-sharing.ipynb` |
| `experiments/B_communication_grpo/` (all files) | `Tonny/` |
| `experiments/B_communication_grpo/06_comm_grpo_kaggle.ipynb` | `Tonny/06-comm-grpo-kaggle-run-ipynb.ipynb` |
| `experiments/B_communication_grpo/07_replication_action_level_grpo_1000.ipynb` | `dialop/notebooks/rl-fouziya-close-2nd.ipynb` |
| `experiments/C_fixed_belief_partner/C1_fixed_belief_partner_benchmark.ipynb` | `dialop/notebooks/10_rule_partner_benchmark.ipynb` |
| `experiments/C_fixed_belief_partner/plot_benchmark_summary.py` | `dialop/notebooks/plot_benchmark_summary.py` |
| `experiments/reward_sensitivity/RS1_P3_fair_reward_1000.ipynb` | `dialop/notebooks/Exact-Values-Shared-Fair.ipynb` |
| `experiments/reward_sensitivity/RS2_P3_selfish_reward_1000.ipynb` | `dialop/notebooks/exact-values-shared-selfish.ipynb` |
| `experiments/reward_sensitivity/RS3_P4_fair_reward_500.ipynb` | `dialop/notebooks/sr-no-exact-values-shared-fair.ipynb` |
| `experiments/reward_sensitivity/RS4_P4_selfish_reward_500.ipynb` | `dialop/notebooks/sr-no-exact-values-shared-selfish.ipynb` |
