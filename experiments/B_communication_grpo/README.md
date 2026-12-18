# Experiment B: Communication-focused GRPO

Report §4.3 (method) and §5.2 (results), Table 4, Table 5, Figures 4, 8 and 9.

Under **P1** (exact scores + exact priorities), Agent 2 may share up to three of its own scores in a free-text
reply as well as choose a move. Agent 1 updates its estimates with the shared scores before applying the 80 %
rule. The prompt shows Agent 1's predicted utility share for each offer, with and without sharing. Training uses a
lenient format penalty, a reward for useful disclosure, and oversampling of worlds where sharing is optimal.
LoRA rank 16, 500 updates.

## Code

| Module | Contents |
|---|---|
| `comm_env.py` | 4×4 world generator, metrics, solver menu, multi-turn `NegotiationGame`, Gymnasium `NegotiationEnv` |
| `partners.py` | Rule partner, scripted baselines, wrapper for trained policies |
| `llm_task.py` | One-turn LLM message task and reward-spread preflight |
| `pdf_task.py` | The three-turn protocol: Agent 1, disclosure conditions, reply format, prompt builder and parser, scripted receivers |
| `pdf_ppo.py` | MaskablePPO receiver (non-LLM RL baseline) |
| `llm_grpo.py` | Qwen 4-bit + LoRA loading, evaluation, minimal GRPO loop |
| `comm_grpo.py` | The changes that make communication learnable (format leniency, partner table, informative sampling, sharing credit) |
| `tests/` | pytest suites (`python -m pytest tests -q`) |

## Notebooks (run in order)

| Notebook | Purpose | Hardware |
|---|---|---|
| `01_communication_env` | The game. Checks that communication can change the outcome | CPU |
| `02_ppo_communication` | PPO learns what to share, when to propose and when to accept (multi-turn) | CPU |
| `03_llm_preflight` | Is there a learning signal for a one-turn LLM message? | CPU |
| `04_pdf_receiver_ppo` | Three-turn protocol with a PPO receiver | CPU |
| `05_pdf_receiver_llm_grpo` | Same protocol with a Qwen receiver: pretrained evaluation, then GRPO | Kaggle T4 |
| `06_comm_grpo_kaggle` | **Main Experiment B run:** communication-focused GRPO, compared with pretrained, PPO and scripted receivers | Kaggle T4 |
| `07_replication_action_level_grpo_1000` | Independent action-level re-implementation, 1,000 updates against frozen Qwen (report Fig. 9, Table 5) | Kaggle T4 |

**Running locally:** open the notebook from this folder (the working directory must contain `comm_env.py`).
**On Kaggle:** upload this folder as a dataset. The first cell finds the modules under `/kaggle/input` and copies
them to `/kaggle/working`.

**Key results (100 test worlds, P1, c = 1):** return 0.485 → 0.649, above the best rule-based receiver in the
original comparison (0.603). Accepted counteroffers rose from 76 % to 97 %. The prompt's partner table contributed
+0.083 and GRPO a further +0.081. The trained policy shared **no** scores. A scripted receiver that shares only when
it changes Agent 1's decision reaches the bound of 0.684.

Original locations (before the reorganisation): `Tonny/` and `dialop/notebooks/rl-fouziya-close-2nd.ipynb`.
