# Experiment A: Negotiation-focused GRPO under partial disclosure

Report §4.2 (method) and §5.1 (results), Table 3, Figures 3 and 7.

Agent 1 (frozen Qwen) opens with an offer and discloses either **exact scores (P3)** or **low / medium / high
ratings (P4)**. Agent 2 has six actions: accept the opening, or pick one of five solver counteroffers. It is trained
with GRPO for 500 updates, then extended to 1,000. Both policies are also tested against the rule-based partner.

| Notebook | Disclosure | Updates | Notes |
|---|---|---|---|
| `A1_P4_low_med_high_grpo_500.ipynb` | P4 | 500 | Pilot-to-full resumable run with partner calibration. Base for A2, A3 and the reward study |
| `A2_P4_low_med_high_grpo_500_to_1000.ipynb` | P4 | 500 → 1,000 | Restores A1's checkpoint and sampling plan, then continues training |
| `A3_P3_exact_scores_grpo_1000.ipynb` | P3 | 1,000 | Fresh run with the same settings as A2, under exact-score disclosure |

**Key results (100 test worlds, 500 updates):** return 0.510 → 0.611 under P3 (+0.101, significant) and
0.517 → 0.564 under P4 (not significant). Under P3, fairness rose by 24.1 % and the fallback rate fell from 25 % to
12 %. The best hand-coded rule still scored higher in both conditions.

Original file names (before the reorganisation): `New_Anestis_rl-project.ipynb`,
`Anestis-rl-project-grpo-1000-4th-problem-no-exact-values-sharing.ipynb`,
`Anestis-rl-project-grpo-1000-3rd-problem-exact-values-sharing.ipynb`.
