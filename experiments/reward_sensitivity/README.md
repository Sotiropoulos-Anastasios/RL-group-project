# Sensitivity to reward weights (post-presentation study)

Report §4.5 (method) and §5.4 (results), Table 2, Table 6, Table 7, Figure 6.

Following feedback from our presentation, we varied the own-utility weight λU and fairness weight λF at a fixed
quality weight λQ = 0.4. The partner (frozen Qwen), worlds and disagreement cost (c = 1) are the same as in
Experiment A.

| Notebook | Disclosure | Reward | λQ / λU / λF | Updates |
|---|---|---|---|---|
| `RS1_P3_fair_reward_1000.ipynb` | P3 exact scores | fair | 0.4 / 0.1 / 0.5 | 1,000 |
| `RS2_P3_selfish_reward_1000.ipynb` | P3 exact scores | selfish | 0.4 / 0.5 / 0.1 | 1,000 |
| `RS3_P4_fair_reward_500.ipynb` | P4 low / med / high | fair | 0.4 / 0.1 / 0.5 | 500 |
| `RS4_P4_selfish_reward_500.ipynb` | P4 low / med / high | selfish | 0.4 / 0.5 / 0.1 | 500 |

The default weights (0.4 / 0.3 / 0.3) are the Experiment A runs in [`../A_negotiation_grpo/`](../A_negotiation_grpo/).

**Key results:** with the fair reward, fairness rose from 0.290 to 0.402 (P3) and from 0.289 to 0.366 (P4).
Fallbacks fell to 11 % and 10 %, and quality changed by less than 0.01. With the selfish reward, the policy stayed
identical to the untrained model (many groups had zero advantage). The public greedy rule came within 5 % of the
best action, so better actions existed but were not explored.

Original file names (before the reorganisation): `Exact-Values-Shared-Fair.ipynb`,
`exact-values-shared-selfish.ipynb`, `sr-no-exact-values-shared-fair.ipynb`,
`sr-no-exact-values-shared-selfish.ipynb` (all in `dialop/notebooks/`).
