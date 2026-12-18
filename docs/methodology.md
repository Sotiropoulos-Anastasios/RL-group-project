# Methodology

A summary of the report's Sections 2–4. Each notebook's opening cells describe its own variant in full.

## 1. Problem formulation

Agent 2 makes one decision per negotiation, so we treat it as a **contextual bandit**:
max_θ E_x E_{a∼π_θ(·|x)} [R(x, a)], where *x* is the negotiation prompt, *a* the response and *R* the terminal reward.

## 2. Environment

- **World.** A suitability matrix S ∈ {0, …, 100}^{4×4}. An assignment σ is a bijection from reviewers to papers
  (4! = 24 options).
- **Partial observability.** Each agent sees each score independently with probability 0.5. Scores neither agent
  sees are set to 50.
- **Private priorities.** The four papers are split into two disjoint priority sets of two. Agents 1 and 2 give
  weight 5 and 6 respectively to their own priority papers, and 1 to the rest.
- **Conflict filter.** Only worlds where no assignment maximises both agents' private utilities are kept.

## 3. Metrics and reward

With m(σ) = (1/400) Σ_r S_{r,σ(r)}:

| Metric | Definition |
|---|---|
| Quality | Q(σ) = m(σ) / max_σ′ m(σ′) |
| Fairness | F(σ) = (1/100) min_r S_{r,σ(r)} |
| Private utility | U_i(σ) = 0.3 m(σ) + 0.7 Σ_r w_i(σ(r)) S_{r,σ(r)} / (100 Σ_p w_i(p)) |

**Reward:** R(σ) = λQ Q + λU U2 + λF F, with default weights (0.4, 0.3, 0.3). A rejected counteroffer triggers a
hybrid fallback (a random valid combination of the two offers' pairs) and pays (1 − c) R_fallback, where *c* is the
disagreement cost.

## 4. Protocol

1. **Agent 1** proposes an opening assignment and discloses what the condition allows.
2. **Agent 2** chooses from A = {ACCEPT, C1, …, C5}: accept the opening, or pick one of five counteroffers that
   its solver builds from its own information (its observations, Agent 1's disclosure, 50 for unknown cells).
   In Experiment B, it may also share up to three of its own scores.
3. **Agent 1** accepts the counteroffer if it keeps ≥ 80 % of its best estimated utility, otherwise rejects.

**Partners.** The *rule-based* partner applies the 80 % criterion exactly. The *frozen LLM* partner is
Qwen2.5-1.5B-Instruct (adapter disabled). Its acceptance threshold is calibrated on 20 worlds and validated on 10
more (seeds 24000–24029).

## 5. Disclosure conditions

| Condition | Scores disclosed by Agent 1 | Agent 1's priorities | Used in |
|---|---|---|---|
| P1 | exact | exact numbers | Exp. B |
| P2 | exact | in words | Exp. C, B transfer test |
| P3 | exact | hidden | Exp. A, C, reward study |
| P4 | low / medium / high (→ 16.5 / 50 / 83.5) | hidden | Exp. A, reward study |

## 6. Training: GRPO + QLoRA

- **Model:** Qwen2.5-1.5B-Instruct, 4-bit NF4, frozen. Trainable LoRA adapter on Agent 2 only (rank 8, α = 16;
  rank 16 in Experiment B).
- **Per update:** sample 4 training worlds by weight, 8 actions per world. Rewards are normalised within each world:
  Â_i = (R_i − R̄)/(s_R + 1e-4).
- **Objective:** clipped ratio (ε = 0.2) minus β·k3 KL estimate to the frozen reference (β = 0.04), AdamW, lr 1e-5.
- **Informative sampling:** worlds where a counteroffer can beat the opening are sampled ×3, and worlds where all
  actions give the same reward ×0.3, because equal rewards give zero advantage.
- **Budget:** 500 or 1,000 updates. Every 50 updates the adapter with the best greedy development return is kept.
- **Data:** 1,000 training worlds (seeds 10000–10999), 50 development (25000–25049), 100 test (20000–20099).

## 7. Evaluation

- **Baselines:** the untrained model, always accept the opening, a local welfare rule, and hand-coded rules that use
  Agent 1's disclosure and the public 80 % threshold (e.g. *public greedy*).
- **Upper bounds:** R*_global = max over all 24 assignments (complete information), and R*_menu(x) = max over the
  six available actions. Their difference is the loss due to the protocol. The gap between the policy and
  R*_menu is the room left for better action selection.
- **Outcome shares:** opening accepted / counteroffer accepted / rejected → fallback / invalid reply.
- **Uncertainty:** paired per-world differences with 95 % bootstrap confidence intervals over the 100 test worlds
  (single model and training seed).

## 8. PPO baseline (Experiment B code)

`experiments/B_communication_grpo/` also trains a MaskablePPO receiver (sb3-contrib) on the same worlds and metrics,
as a non-LLM RL comparison (notebooks 02 and 04).
