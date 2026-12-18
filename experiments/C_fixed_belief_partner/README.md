# Experiment C: Negotiation with a fixed-belief partner

Report §4.4 (method) and §5.3 (results), Figures 5 and 10.

Agent 1 is a deterministic rule partner that keeps its **initial beliefs** throughout. Agent 2 knows the 80 % rule
and the disagreement cost *c*, but receives no acceptance predictions and cannot share scores. For each
*c* ∈ {0, 0.25, 0.5, 0.75, 1}, policies are trained on **scores only (P3)** or **scores + priorities in words (P2)**.

| File | Purpose |
|---|---|
| `C1_fixed_belief_partner_benchmark.ipynb` | Training and evaluation across disagreement costs and disclosure conditions. Set `INFORMATION_CONDITIONS` and `DISAGREEMENT_COSTS` in the configuration cell. `MODE = "reevaluate"` re-scores a saved run on CPU without loading a model |
| `plot_benchmark_summary.py` | Plots `benchmark_summary.csv` from a run: decision shares and gaps to the best menu action by disagreement cost (Figure 5). Usage: put the CSV next to the script and run `python plot_benchmark_summary.py`, or call `plot_disagreement_costs(run_folder_or_csv, output_dir=...)` |

**Key results:** Agent 2 chose the offer maximising its own estimated utility in 99.9 % of decisions. Acceptance
was 71 % in every condition (72–76 % before training). The gap to maximum private utility fell from about 12 % to
under 1 %. Quality rose and fairness fell. The welfare gain at *c* = 0 shrank as disagreement became more costly.

Original file names (before the reorganisation): `dialop/notebooks/10_rule_partner_benchmark.ipynb` and
`dialop/notebooks/plot_benchmark_summary.py`.
