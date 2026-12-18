# Experiments

One folder per experiment in the report. All runs use `Qwen/Qwen2.5-1.5B-Instruct` (4-bit NF4, frozen) with a
trainable LoRA adapter for Agent 2 only. They train with GRPO and are evaluated on the same 100 held-out test
worlds (seeds 20000–20099).

| Report section | Folder | Question | Partner | Disclosure |
|---|---|---|---|---|
| §4.2 / §5.1 **Experiment A** | [`A_negotiation_grpo/`](A_negotiation_grpo/) | Does GRPO improve offer selection under partial disclosure? | frozen Qwen (+ rule at test) | P3, P4 |
| §4.3 / §5.2 **Experiment B** | [`B_communication_grpo/`](B_communication_grpo/) | Can Agent 2 learn *what to disclose* as well as what to offer? | rule (+ frozen Qwen in replication) | P1 |
| §4.4 / §5.3 **Experiment C** | [`C_fixed_belief_partner/`](C_fixed_belief_partner/) | How does the disagreement cost *c* change learned behaviour against a fixed-belief partner? | rule, fixed beliefs | P2, P3 |
| §4.5 / §5.4 **Reward sensitivity** | [`reward_sensitivity/`](reward_sensitivity/) | What changes when the reward favours fairness or private utility? | frozen Qwen | P3, P4 |

Disclosure conditions (what Agent 1 reveals): **P1** exact scores + exact priorities, **P2** exact scores +
priorities in words, **P3** exact scores only, **P4** low / medium / high ratings (encoded as 16.5 / 50 / 83.5).

## Shared settings (report Table 1)

| Setting | Value |
|---|---|
| Train / dev / test worlds | 1,000 / 50 / 100 (seeds 10000–10999 / 25000–25049 / 20000–20099); partner calibration 24000–24029 |
| GRPO batch | 4 worlds × 8 sampled actions = 32 per update |
| Informative sampling | worlds where a counteroffer can beat the opening ×3, flat worlds ×0.3 |
| LoRA | rank 8, α = 16 (rank 16 / α = 32 in Experiment B) |
| Optimizer | AdamW, lr 1e-5, clip ε = 0.2, KL β = 0.04 (k3 estimator) |
| Reward | R = 0.4 Q + 0.3 U2 + 0.3 F; rejection pays (1 − c) R_fallback, default c = 1 |
| Checkpoint | best greedy development return, checked every 50 updates |
| Hardware | one Kaggle T4 GPU |

## Running a notebook

The A, C and reward-sensitivity notebooks are self-contained Kaggle notebooks:

1. Upload the notebook to Kaggle. Set *Accelerator → GPU T4 x1* and *Internet → On*.
2. In the configuration cell, choose `MODE`: `smoke` (minutes, checks that everything runs) → `pilot` (50
   updates) → `full`.
3. Outputs (CSVs, figures, LoRA checkpoints) are written to `/kaggle/working` and zipped at the end.

Experiment B also runs locally. Its notebooks import the Python modules in the same folder (see
[`B_communication_grpo/README.md`](B_communication_grpo/README.md)).

The earlier development notebooks that led to these experiments (environment validation, objectives, protocol
design, first GRPO attempts) are in [`../dialop/notebooks/`](../dialop/notebooks/). See
[`../docs/notebooks.md`](../docs/notebooks.md).
