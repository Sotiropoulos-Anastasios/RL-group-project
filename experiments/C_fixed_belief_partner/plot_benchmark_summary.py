from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation


DECISION_METRICS = {
    "accept_opening_pct": "Opening offer accepted",
    "counter_accepted_pct": "Counteroffer accepted",
    "counter_rejected_pct": "Counteroffer rejected",
    "invalid_response_pct": "Invalid response",
}
MENU_METRICS = {
    "protocol_menu_gap_pct": "Overall reward",
    "fairness_gap_at_menu_optimum_pct": "Fairness",
    "own_utility_gap_at_menu_optimum_pct": "Receiver utility",
    "quality_gap_at_menu_optimum_pct": "Assignment quality",
}
COLORS = ("#0072B2", "#007A57", "#C14F13", "#8E4D9D")
POLICIES = {
    "pretrained": ("Pretrained", "--", "o"),
    "grpo": ("GRPO-trained", "-", "s"),
}


def _plot_group(data, metrics, *, title, is_gap):
    conditions = sorted(data["information"].unique())
    costs = sorted(data["disagreement_cost"].unique())
    columns = min(2, len(conditions))
    rows = ceil(len(conditions) / columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(8.6 * columns, 5.1 * rows), sharey=True,
        squeeze=False, layout="constrained",
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 0.205 / rows))
    fig.text(0.5, 1 - 0.024 / rows, title, ha="center", va="top",
             fontsize=17, fontweight="bold")

    metric_colors = dict(zip(metrics, COLORS))
    policy_handles = [
        Line2D([], [], color="0.3", linestyle=style, marker=marker, label=label,
               markerfacecolor="white" if policy == "pretrained" else "0.3")
        for policy, (label, style, marker) in POLICIES.items()
    ]
    metric_handles = [
        Line2D([], [], color=color, linewidth=2.5, label=metrics[metric])
        for metric, color in metric_colors.items()
    ]
    fig.legend(handles=metric_handles, loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.091 / rows), borderaxespad=0,
               ncols=len(metrics), fontsize=9, frameon=False)
    fig.legend(handles=policy_handles, loc="upper center",
               bbox_to_anchor=(0.5, 1 - 0.142 / rows), borderaxespad=0,
               ncols=len(POLICIES), fontsize=9, frameon=False)

    for ax, condition in zip(axes.flat, conditions):
        panel = data[data["information"] == condition]
        for metric_index, (metric, color) in enumerate(metric_colors.items()):
            for policy_index, (policy, (_, style, marker)) in enumerate(POLICIES.items()):
                selected = panel[(panel["metric"] == metric) & (panel["policy"] == policy)]
                curve = selected.set_index("disagreement_cost").reindex(costs)
                mean = curve["mean"].to_numpy()
                se = curve["se"].to_numpy()
                transform = ax.transData

                if len(costs) == 1:
                    # Keep coincident markers visible while retaining the same data cost.
                    series_index = metric_index * len(POLICIES) + policy_index
                    center = (len(metrics) * len(POLICIES) - 1) / 2
                    offset = (series_index - center) * 8 / 72
                    transform += ScaledTranslation(offset, 0, fig.dpi_scale_trans)
                    if np.isfinite(mean[0]):
                        spread = 2 * se[0] if np.isfinite(se[0]) else 0
                        ax.update_datalim([
                            (costs[0], mean[0] - spread), (costs[0], mean[0] + spread),
                        ])

                ax.errorbar(
                    costs, mean, yerr=2 * se, color=color, ecolor=to_rgba(color, 0.37),
                    linestyle=style, marker=marker, markersize=5.5, linewidth=1.9,
                    markerfacecolor="white" if policy == "pretrained" else color,
                    markeredgewidth=1.4, capsize=3, alpha=0.85, transform=transform,
                    zorder=3,
                )

        ax.set_title(f"Information condition {condition}", fontsize=10, color="0.3", pad=9)
        ax.set(xlabel="Disagreement cost", xticks=costs, xticklabels=[f"{cost:g}" for cost in costs])
        if len(costs) == 1:
            ax.set_xlim(costs[0] - 0.08, costs[0] + 0.08)
            ax.axvline(costs[0], color="0.88", linewidth=0.9, zorder=0)
        else:
            ax.margins(x=0.045)

        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        if is_gap:
            ax.axhline(0, color="0.4", linestyle=":", linewidth=1.1, zorder=1)
            ax.margins(y=0.12)
        else:
            ax.set(ylim=(-3, 105), yticks=range(0, 101, 20))
        ax.grid(axis="y", color="0.91", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in list(axes.flat)[len(conditions):]:
        ax.set_visible(False)
    fig.supylabel("Gap from best menu action" if is_gap else "Share of episodes", fontsize=11)
    note = "Error bars show ±2 SE across held-out scenarios."
    if len(costs) == 1:
        note += f" Only cost {costs[0]:g} is available. Markers are offset for visibility."
    fig.supxlabel(note, color="0.35", fontsize=9)
    return fig


def plot_disagreement_costs(source, *, output_dir=None):
    """Save two line charts from a Notebook 10 welfare-arm benchmark."""
    source = Path(source)
    if source.is_dir():
        source = source / "benchmark_summary.csv"
    summary = pd.read_csv(source)
    metrics = (DECISION_METRICS.keys() | MENU_METRICS.keys())
    data = summary[summary["policy"].isin(POLICIES) & summary["metric"].isin(metrics)]
    missing = set(metrics) - set(data["metric"])
    if missing:
        raise ValueError(f"Missing Notebook 10 metrics: {', '.join(sorted(missing))}")
    if set(data["policy"]) != set(POLICIES):
        raise ValueError("The benchmark summary must include pretrained and GRPO evaluations.")

    output_dir = Path(output_dir) if output_dir is not None else source.parent / "menu_metric_plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = output_dir / "decision_proportions.png"
    gap_path = output_dir / "menu_percentage_gaps.png"
    for path, group_metrics, title, is_gap in (
        (decision_path, DECISION_METRICS, "Negotiation decisions by disagreement cost", False),
        (gap_path, MENU_METRICS, "Percentage gaps from the best menu action", True),
    ):
        fig = _plot_group(data, group_metrics, title=title, is_gap=is_gap)
        fig.savefig(path, dpi=200, facecolor="white")
        plt.close(fig)

    return decision_path, gap_path

if __name__ == "__main__":
    source = Path(__file__).resolve().with_name("benchmark_summary.csv")

    for figure_path in plot_disagreement_costs(source):
        print(figure_path)