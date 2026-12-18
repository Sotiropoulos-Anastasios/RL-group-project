# Notebook catalogue

Each notebook opens with a markdown cell giving its research question, what it reuses and how to run it. Run it
top to bottom from a fresh kernel. Settings live in one configuration cell near the top.

**Hardware:** CPU = laptop CPU. GPU = local CUDA GPU (8 GB is enough). Kaggle = Kaggle T4 GPU.

## Part 1: final experiments (`experiments/`)

These produce every result in the report. The settings shared by all of them are in
[`../experiments/README.md`](../experiments/README.md).

### Experiment A: negotiation-focused GRPO (`experiments/A_negotiation_grpo/`)

| Notebook | Disclosure | Updates | Hardware |
|---|---|---|---|
| `A1_P4_low_med_high_grpo_500` | P4 | 500 | Kaggle |
| `A2_P4_low_med_high_grpo_500_to_1000` | P4 | 500 → 1,000 (continues A1) | Kaggle |
| `A3_P3_exact_scores_grpo_1000` | P3 | 1,000 | Kaggle |

### Experiment B: communication-focused GRPO (`experiments/B_communication_grpo/`)

| Notebook | Purpose | Hardware |
|---|---|---|
| `01_communication_env` | The multi-turn game. Checks that communication can change outcomes | CPU |
| `02_ppo_communication` | PPO learns what to share, when to propose and when to accept | CPU |
| `03_llm_preflight` | Reward-spread check: is there a learning signal for one LLM message? | CPU |
| `04_pdf_receiver_ppo` | Three-turn protocol with a PPO receiver | CPU |
| `05_pdf_receiver_llm_grpo` | Same protocol with a Qwen receiver: pretrained evaluation + GRPO | Kaggle |
| `06_comm_grpo_kaggle` | **Main Experiment B run** (P1, c = 1, 500 updates) | Kaggle |
| `07_replication_action_level_grpo_1000` | Independent action-level replication, 1,000 updates, frozen-Qwen partner | Kaggle |

### Experiment C: fixed-belief partner (`experiments/C_fixed_belief_partner/`)

| File | Purpose | Hardware |
|---|---|---|
| `C1_fixed_belief_partner_benchmark` | GRPO vs pretrained across c ∈ {0, 0.25, 0.5, 0.75, 1} under P2 and P3. Can re-score saved runs on CPU | Kaggle / CPU |
| `plot_benchmark_summary.py` | Decision-share and menu-gap plots by disagreement cost (Figure 5) | CPU |

### Reward sensitivity (`experiments/reward_sensitivity/`)

| Notebook | Disclosure | λQ / λU / λF | Updates |
|---|---|---|---|
| `RS1_P3_fair_reward_1000` | P3 | 0.4 / 0.1 / 0.5 | 1,000 |
| `RS2_P3_selfish_reward_1000` | P3 | 0.4 / 0.5 / 0.1 | 1,000 |
| `RS3_P4_fair_reward_500` | P4 | 0.4 / 0.1 / 0.5 | 500 |
| `RS4_P4_selfish_reward_500` | P4 | 0.4 / 0.5 / 0.1 | 500 |

## Part 2: development history (`dialop/notebooks/`)

These notebooks built and validated the environment, objectives and protocol that the experiments use. Run them from
`dialop/notebooks/`. They import `dialop` and `prosocial_rl` from the parent folder and write to
`../results/<phase>/<timestamp>/`.

| Notebook | Stage | Purpose | Hardware | Output |
|---|---|---|---|---|
| `01_dialop_environment` | Environment | Reproduce the original game, verify rewards, non-learning baselines | CPU | `results/phase1/` |
| `02_environment_validation` | Environment | Validate our patched environment (parsing, validation, scoring) | CPU | none |
| `03_episode_management` | Objectives | Bounded, logged two-agent episodes (`prosocial_rl.episode`) | CPU | `results/phase2a/` |
| `04_conflicting_objectives` | Objectives | Do private priorities create real conflict? Pareto frontier, α sensitivity | CPU | `results/phase2b/` |
| `05_human_centered_rewards` | Objectives | Quality–fairness frontier, β sensitivity | CPU | `results/phase2c/` |
| `06_llm_interaction_baseline` | LLM baselines | Can two frozen Qwen models exchange private information? | GPU (`RUN_LLM=False` → CPU) | `results/phase3a/` |
| `06c_llm_communication_solver` | LLM baselines | Solver-assisted communication, communication-gain diagnostics | GPU / CPU | `results/phase3c_communication/` |
| `06d_shared_goals_batch` | LLM baselines | Shared goals across scenarios, LLM vs solver receivers | GPU / CPU | `results/phase3d_shared_goals/` |
| `07_solver_assisted_negotiation` | Protocol | Solver-assisted bargaining, v1 | GPU / CPU | `results/phase07_bargaining/` |
| `07b_solver_assisted_negotiation_fixed` | Protocol | Corrected LLM interface | GPU / CPU | `results/phase07b_bargaining_interface/` |
| `07c_receiver_negotiation` | Protocol | Agent 2 becomes the trainable receiver | GPU / CPU | `results/phase07c_receiver/` |
| `07d_reciprocal_negotiation` | Protocol | Reciprocal negotiation, persistent beliefs, hybrid arbitration | GPU / CPU | `results/phase07d_reciprocal/` |
| `07d_reciprocal_negotiation_interface_fixed` | Protocol | Interface fix for 07d | GPU / CPU | `results/phase07d_interface_fixed/` |
| `07e_terminal_acceptance_negotiation` | Protocol | **Final protocol:** opening → response → optional final decision | GPU / CPU | `results/phase07e_terminal_acceptance/` |
| `08_grpo_receiver_training` | First GRPO | TRL `GRPOTrainer`; 20/20 invalid completions | GPU | `results/phase08_grpo/` |
| `08b_staged_grpo_receiver_training_fixed` | First GRPO | Fix: custom staged GRPO over constrained choices | GPU | `results/phase08_grpo/` |
| `09_overnight_two_llm_grpo` | First GRPO | Frozen Qwen Agent 1 + QLoRA Agent 2 on one shared base model; became the template for Experiment A | GPU (8 GB) | not committed |

## Suggested reading order

1. [`demo/demo.py`](../demo/demo.py): the game in 10 seconds.
2. `experiments/B_communication_grpo/01_communication_env`: why communication can matter.
3. `dialop/notebooks/07e_terminal_acceptance_negotiation`: the final protocol.
4. `experiments/A_negotiation_grpo/A3_P3_exact_scores_grpo_1000`: the main GRPO pipeline.
5. `experiments/B_communication_grpo/06_comm_grpo_kaggle`, `C1`, `RS1`–`RS4`: the remaining results.
