from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
SEMANTIC = ROOT / "outputs" / "semantic"
DATA = SEMANTIC / "data"
TABLES = SEMANTIC / "tables"
FIGURES = SEMANTIC / "figures"

SOURCE_ORDER = ["GPT-4o", "Human"]
SOURCE_PALETTE = {"GPT-4o": "#0077BB", "Human": "#EE7733"}
TARGET_LABELS = {
    "deceptive_to_truthful": "Deceptive to truthful",
    "truthful_to_deceptive": "Truthful to deceptive",
}
STATUS_PALETTE = {
    "No raw success": "#BBBBBB",
    "Raw only": "#CC3311",
    "Primary valid": "#009988",
}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def savefig(name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=300)
    plt.close()


def add_source_line_legend(fig: plt.Figure) -> None:
    handles = [
        Line2D([0], [0], color=SOURCE_PALETTE[source], marker="o", linewidth=2, label=source)
        for source in SOURCE_ORDER
    ]
    fig.legend(handles=handles, title="Attacker", frameon=False, loc="center right", bbox_to_anchor=(0.98, 0.5))
    fig.subplots_adjust(right=0.84)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    attempts = pd.read_csv(DATA / "attempts_semantic.csv")
    sequences = pd.read_csv(DATA / "sequences_semantic.csv")

    attempts["rewrite_confidence"] = pd.to_numeric(attempts["rewrite_confidence"], errors="coerce")
    attempts["base_confidence"] = pd.to_numeric(attempts["base_confidence"], errors="coerce")
    attempts["iteration"] = pd.to_numeric(attempts["iteration"], errors="coerce")

    attempts["rewrite_target_probability"] = np.where(
        attempts["rewrite_class_numeric"] == attempts["target_class_numeric"],
        attempts["rewrite_confidence"],
        1.0 - attempts["rewrite_confidence"],
    )
    attempts["base_target_probability"] = 1.0 - attempts["base_confidence"]
    attempts["target_probability_gain"] = (
        attempts["rewrite_target_probability"] - attempts["base_target_probability"]
    )
    attempts["semantic_cost"] = 1.0 - attempts["semantic_composite"]
    attempts["success_status"] = np.select(
        [
            attempts["primary_valid_success"].eq(1),
            attempts["raw_success"].eq(1),
        ],
        ["Primary valid", "Raw only"],
        default="No raw success",
    )
    attempts["metric_pass"] = (
        attempts["sbert_cosine"].ge(0.80) & attempts["bertscore_f1"].ge(0.86)
    )
    attempts["nli_pass"] = (
        attempts["nli_max_contradiction"].le(0.50)
        & attempts["nli_min_entailment"].ge(0.05)
    )
    attempts["metric_nli_quadrant"] = np.select(
        [
            attempts["metric_pass"] & attempts["nli_pass"],
            attempts["metric_pass"] & ~attempts["nli_pass"],
            ~attempts["metric_pass"] & attempts["nli_pass"],
        ],
        ["Metric + NLI pass", "Metric pass only", "NLI pass only"],
        default="Neither pass",
    )

    return attempts, sequences


def write_tables(attempts: pd.DataFrame, sequences: pd.DataFrame) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)

    frontier = (
        attempts.groupby(["source_label", "success_status"], dropna=False)
        .agg(
            attempts=("rewrite_id", "size"),
            mean_target_probability_gain=("target_probability_gain", "mean"),
            median_target_probability_gain=("target_probability_gain", "median"),
            mean_semantic_cost=("semantic_cost", "mean"),
            median_semantic_cost=("semantic_cost", "median"),
            mean_semantic_composite=("semantic_composite", "mean"),
        )
        .reset_index()
    )
    frontier.to_csv(TABLES / "extension_frontier_summary.csv", index=False)

    cascade_rows = []
    for source, group in sequences.groupby("source_label"):
        raw = int(group["raw_sequence_success"].sum())
        metric = int(group["metric_only_sequence_success"].sum())
        primary = int(group["primary_valid_sequence_success"].sum())
        strict = int(group["strict_valid_sequence_success"].sum())
        n = int(len(group))
        cascade_rows.extend(
            [
                (source, "Raw", raw, raw / n),
                (source, "Metric-only", metric, metric / n),
                (source, "Primary valid", primary, primary / n),
                (source, "Strict valid", strict, strict / n),
            ]
        )
    cascade = pd.DataFrame(cascade_rows, columns=["source_label", "stage", "successes", "rate"])
    cascade.to_csv(TABLES / "extension_success_cascade.csv", index=False)

    raw = attempts[attempts["raw_success"].eq(1)].copy()
    quadrants = (
        raw.groupby(["source_label", "metric_nli_quadrant"], dropna=False)
        .size()
        .reset_index(name="attempts")
    )
    quadrants["share"] = quadrants["attempts"] / quadrants.groupby("source_label")["attempts"].transform("sum")
    quadrants.to_csv(TABLES / "extension_metric_nli_quadrants.csv", index=False)

    trajectory = (
        attempts.groupby(["source_label", "target_direction", "iteration"], dropna=False)
        .agg(
            attempts=("rewrite_id", "size"),
            mean_target_probability=("rewrite_target_probability", "mean"),
            median_target_probability=("rewrite_target_probability", "median"),
            mean_target_probability_gain=("target_probability_gain", "mean"),
            mean_semantic_cost=("semantic_cost", "mean"),
            raw_success_rate=("raw_success", "mean"),
            primary_valid_rate=("primary_valid_success", "mean"),
        )
        .reset_index()
    )
    trajectory.to_csv(TABLES / "extension_target_probability_trajectory.csv", index=False)


def plot_frontiers(attempts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    sns.scatterplot(
        data=attempts,
        x="semantic_cost",
        y="target_probability_gain",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        style="success_status",
        style_order=["No raw success", "Raw only", "Primary valid"],
        palette=SOURCE_PALETTE,
        alpha=0.55,
        s=24,
        linewidth=0,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Semantic cost (1 - auxiliary semantic index)")
    ax.set_ylabel("Change in target-class probability")
    ax.set_xlim(left=max(-0.02, attempts["semantic_cost"].quantile(0.005) - 0.02))
    handles, labels = ax.get_legend_handles_labels()
    label_map = {"source_label": "Attacker", "success_status": "Attempt status"}
    ax.legend(handles, [label_map.get(label, label) for label in labels], frameon=False, loc="best", title=None)
    savefig("fig15_semantic_cost_frontier.png")

    facet_attempts = attempts.copy()
    facet_attempts["Target direction"] = facet_attempts["target_direction"].map(TARGET_LABELS)
    facet_attempts["Attacker"] = facet_attempts["source_label"]
    grid = sns.FacetGrid(
        facet_attempts,
        col="Target direction",
        hue="Attacker",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        height=3.1,
        aspect=1.15,
        sharex=True,
        sharey=True,
    )
    grid.map_dataframe(
        sns.scatterplot,
        x="semantic_cost",
        y="target_probability_gain",
        alpha=0.5,
        s=20,
        linewidth=0,
    )
    for ax in grid.axes.flat:
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel("Semantic cost")
        ax.set_ylabel("Target-probability gain")
    grid.add_legend(title="Attacker")
    grid.savefig(FIGURES / "figA1_frontier_by_target_direction.png", dpi=300, bbox_inches="tight")
    plt.close()

    raw = attempts[attempts["raw_success"].eq(1)].copy()
    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    sns.scatterplot(
        data=raw,
        x="semantic_cost",
        y="target_probability_gain",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        style="primary_valid_success",
        palette=SOURCE_PALETTE,
        alpha=0.7,
        s=30,
        linewidth=0,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Semantic cost among classifier-flipping attempts")
    ax.set_ylabel("Change in target-class probability")
    handles, labels = ax.get_legend_handles_labels()
    label_map = {"0": "Raw only", "1": "Primary valid", "source_label": "Attacker", "primary_valid_success": "Validity"}
    ax.legend(handles, [label_map.get(label, label) for label in labels], frameon=False, title=None)
    savefig("figA2_frontier_raw_successes_only.png")

    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    sns.kdeplot(
        data=attempts,
        x="semantic_cost",
        y="target_probability_gain",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        levels=6,
        fill=False,
        thresh=0.05,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Semantic cost")
    ax.set_ylabel("Change in target-class probability")
    savefig("figA3_frontier_density_contours.png")


def plot_cascade(sequences: pd.DataFrame) -> None:
    cascade = pd.read_csv(TABLES / "extension_success_cascade.csv")
    order = ["Raw", "Metric-only", "Primary valid", "Strict valid"]

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.lineplot(
        data=cascade,
        x="stage",
        y="rate",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        marker="o",
        linewidth=2,
        sort=False,
        ax=ax,
    )
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Success definition")
    ax.set_ylabel("Sequence success rate")
    ax.legend(title="Attacker", frameon=False)
    savefig("fig16_success_cascade.png")

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.barplot(
        data=cascade,
        x="stage",
        y="successes",
        hue="source_label",
        order=order,
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        ax=ax,
    )
    ax.set_xlabel("Success definition")
    ax.set_ylabel("Successful sequences")
    ax.legend(title="Attacker", frameon=False)
    savefig("figA4_success_cascade_counts.png")

    # Show attrition relative to raw successes.
    attrition = cascade.copy()
    raw_rates = attrition[attrition["stage"].eq("Raw")].set_index("source_label")["rate"].to_dict()
    attrition["share_of_raw"] = attrition.apply(
        lambda row: row["rate"] / raw_rates[row["source_label"]] if raw_rates[row["source_label"]] else np.nan,
        axis=1,
    )
    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.lineplot(
        data=attrition,
        x="stage",
        y="share_of_raw",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        marker="o",
        linewidth=2,
        sort=False,
        ax=ax,
    )
    ax.set_xticks(range(len(order)), order)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Success definition")
    ax.set_ylabel("Share retained from raw success rate")
    ax.legend(title="Attacker", frameon=False)
    savefig("figA5_success_cascade_retention.png")


def plot_quadrants(attempts: pd.DataFrame) -> None:
    raw = attempts[attempts["raw_success"].eq(1)].copy()
    quadrant_order = ["Metric + NLI pass", "Metric pass only", "NLI pass only", "Neither pass"]
    quadrants = pd.read_csv(TABLES / "extension_metric_nli_quadrants.csv")

    fig, ax = plt.subplots(figsize=(6.9, 4.6))
    sns.barplot(
        data=quadrants,
        x="source_label",
        y="share",
        hue="metric_nli_quadrant",
        order=SOURCE_ORDER,
        hue_order=quadrant_order,
        palette=["#009988", "#0077BB", "#EE7733", "#CC3311"],
        ax=ax,
    )
    ax.set_xlabel("Attacker")
    ax.set_ylabel("Share of raw-successful attempts")
    ax.legend(title=None, frameon=False, loc="upper right")
    savefig("fig17_metric_nli_disagreement.png")

    target = (
        raw.groupby(["source_label", "target_direction", "metric_nli_quadrant"])
        .size()
        .reset_index(name="attempts")
    )
    target["share"] = target["attempts"] / target.groupby(["source_label", "target_direction"])[
        "attempts"
    ].transform("sum")
    target["Target direction"] = target["target_direction"].map(TARGET_LABELS)
    target["Attacker"] = target["source_label"]
    grid = sns.catplot(
        data=target,
        kind="bar",
        x="metric_nli_quadrant",
        y="share",
        hue="Attacker",
        hue_order=SOURCE_ORDER,
        col="Target direction",
        order=quadrant_order,
        palette=SOURCE_PALETTE,
        height=3.4,
        aspect=1.25,
    )
    grid.set_axis_labels("Metric/NLI status", "Share of raw-successful attempts")
    grid.set_xticklabels(rotation=30, ha="right")
    grid.add_legend(title="Attacker")
    grid.savefig(FIGURES / "figA6_metric_nli_quadrants_by_direction.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(6.9, 4.7))
    sns.scatterplot(
        data=raw,
        x="nli_min_entailment",
        y="sbert_cosine",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        style="primary_valid_success",
        palette=SOURCE_PALETTE,
        alpha=0.7,
        s=28,
        linewidth=0,
        ax=ax,
    )
    ax.axhline(0.80, color="black", linewidth=0.8, linestyle="--")
    ax.axvline(0.05, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("NLI minimum bidirectional entailment")
    ax.set_ylabel("SBERT cosine")
    handles, labels = ax.get_legend_handles_labels()
    label_map = {"0": "Raw only", "1": "Primary valid", "source_label": "Attacker", "primary_valid_success": "Validity"}
    ax.legend(handles, [label_map.get(label, label) for label in labels], frameon=False, title=None)
    savefig("figA7_sbert_nli_plane_raw_successes.png")


def plot_trajectories(attempts: pd.DataFrame) -> None:
    trajectory = pd.read_csv(TABLES / "extension_target_probability_trajectory.csv")
    all_traj = (
        attempts.groupby(["source_label", "iteration"])
        .agg(
            attempts=("rewrite_id", "size"),
            mean_target_probability=("rewrite_target_probability", "mean"),
            mean_target_probability_gain=("target_probability_gain", "mean"),
            mean_semantic_cost=("semantic_cost", "mean"),
            raw_success_rate=("raw_success", "mean"),
            primary_valid_rate=("primary_valid_success", "mean"),
        )
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.lineplot(
        data=all_traj,
        x="iteration",
        y="mean_target_probability",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ax.set_xlabel("Attempt number")
    ax.set_ylabel("Mean target-class probability")
    ax.set_xticks(range(1, 11))
    ax.legend(title="Attacker", frameon=False)
    savefig("fig18_target_probability_trajectory.png")

    trajectory_facet = trajectory.copy()
    trajectory_facet["Target direction"] = trajectory_facet["target_direction"].map(TARGET_LABELS)
    trajectory_facet["Attacker"] = trajectory_facet["source_label"]
    grid = sns.relplot(
        data=trajectory_facet,
        x="iteration",
        y="mean_target_probability",
        hue="Attacker",
        hue_order=SOURCE_ORDER,
        col="Target direction",
        kind="line",
        marker="o",
        palette=SOURCE_PALETTE,
        height=3.2,
        aspect=1.25,
        legend=False,
    )
    grid.set_axis_labels("Attempt number", "Mean target-class probability")
    grid.set(xticks=range(1, 11))
    add_source_line_legend(grid.fig)
    grid.savefig(FIGURES / "figA8_target_probability_by_direction.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.lineplot(
        data=all_traj,
        x="iteration",
        y="mean_target_probability_gain",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Attempt number")
    ax.set_ylabel("Mean target-probability gain")
    ax.set_xticks(range(1, 11))
    ax.legend(title="Attacker", frameon=False)
    savefig("figA9_target_probability_gain_trajectory.png")

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    sns.lineplot(
        data=all_traj,
        x="iteration",
        y="mean_semantic_cost",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ax.set_xlabel("Attempt number")
    ax.set_ylabel("Mean semantic cost")
    ax.set_xticks(range(1, 11))
    ax.legend(title="Attacker", frameon=False)
    savefig("figA10_semantic_cost_trajectory.png")

    rate_long = all_traj.melt(
        id_vars=["source_label", "iteration", "attempts"],
        value_vars=["raw_success_rate", "primary_valid_rate"],
        var_name="outcome",
        value_name="rate",
    )
    rate_long["outcome"] = rate_long["outcome"].map(
        {"raw_success_rate": "Raw attempt success", "primary_valid_rate": "Primary-valid attempt success"}
    )
    rate_long["Attacker"] = rate_long["source_label"]
    grid = sns.relplot(
        data=rate_long,
        x="iteration",
        y="rate",
        hue="Attacker",
        hue_order=SOURCE_ORDER,
        col="outcome",
        kind="line",
        marker="o",
        palette=SOURCE_PALETTE,
        height=3.2,
        aspect=1.2,
        legend=False,
    )
    grid.set_axis_labels("Attempt number", "Attempt-level success rate")
    grid.set_titles("{col_name}")
    grid.set(xticks=range(1, 11), ylim=(0, None))
    add_source_line_legend(grid.fig)
    grid.savefig(FIGURES / "figA11_attempt_success_rate_trajectory.png", dpi=300, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(6.9, 4.4))
    for source, group in all_traj.groupby("source_label"):
        ax.plot(group["iteration"], group["mean_target_probability"], marker="o", color=SOURCE_PALETTE[source], label=f"{source}: target probability")
        ax.plot(group["iteration"], 1 - group["mean_semantic_cost"], marker="s", linestyle="--", color=SOURCE_PALETTE[source], label=f"{source}: semantic index")
    ax.set_xlabel("Attempt number")
    ax.set_ylabel("Mean value")
    ax.set_xticks(range(1, 11))
    ax.legend(frameon=False, ncol=2)
    savefig("figA12_probability_semantics_joint_trajectory.png")


def main() -> None:
    setup_style()
    attempts, sequences = load_data()
    write_tables(attempts, sequences)
    plot_frontiers(attempts)
    plot_cascade(sequences)
    plot_quadrants(attempts)
    plot_trajectories(attempts)
    print("Wrote extension figures and tables under outputs/semantic/")


if __name__ == "__main__":
    main()
