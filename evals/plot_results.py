"""Render the README charts from the saved holdout judgments."""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter


EVAL_DIR = Path(__file__).resolve().parent
METRICS = ("disposition", "correctness", "grounding", "citations")
METRIC_LABELS = ("Response approach", "Correctness", "Grounding", "Citations")
BAR_COLOR = "#D8704C"
INK = "#242320"
MUTED = "#6B6960"
SPINE = "#B8B5AC"


def load_labels(filename):
    report = json.loads((EVAL_DIR / "results" / filename).read_text(encoding="utf-8"))
    return {(turn["case_id"], turn["turn"]): turn["checks"] for turn in report["turns"]}


def kappa(manual, judge):
    count = len(manual)
    observed = sum(left == right for left, right in zip(manual, judge, strict=True)) / count
    left_counts, right_counts = Counter(manual), Counter(judge)
    expected = sum(left_counts[label] * right_counts[label] for label in left_counts) / count**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def plot_bars(title, subtitle, axis_label, values, labels, filename, *, percent=False):
    fig, ax = plt.subplots(figsize=(8, 3.5), facecolor="white")
    fig.subplots_adjust(left=0.11, bottom=0.17, right=0.96, top=0.71)
    fig.text(0.11, 0.89, title, fontsize=21, weight="bold", color=INK)
    fig.text(0.11, 0.80, subtitle, fontsize=11, color=MUTED)

    minimum = -1 if any(value is not None and value < 0 for value in values) else 0
    ax.set(xlim=(-0.52, 3.52), ylim=(minimum, 1.12), ylabel=axis_label)
    ax.yaxis.label.set_color(MUTED)
    ax.set_xticks(range(len(METRICS)), METRIC_LABELS)
    ax.set_yticks([minimum, -0.5, 0, 0.25, 0.5, 0.75, 1] if minimum < 0 else [0, 0.25, 0.5, 0.75, 1])
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(SPINE)
    ax.tick_params(axis="both", labelcolor=MUTED, color=SPINE, labelsize=10)
    ax.tick_params(axis="x", length=0, pad=9)

    # Convert the corner radius from x units to y units so the rounding stays even.
    axes_box = ax.get_window_extent()
    corner_aspect = axes_box.width / 4.04 / (axes_box.height / (1.12 - minimum))
    for index, (value, label) in enumerate(zip(values, labels, strict=True)):
        if value is not None and value != 0:
            ax.add_patch(FancyBboxPatch(
                (index - 0.27, min(0, value)), 0.54, abs(value),
                boxstyle="round,pad=0,rounding_size=0.045",
                mutation_aspect=corner_aspect, facecolor=BAR_COLOR, edgecolor="none",
            ))
        ax.annotate(
            label, (index, max(0, value or 0)), xytext=(0, 6), textcoords="offset points",
            ha="center", va="bottom", color=INK, fontsize=11, weight="bold",
        )

    output = EVAL_DIR / "figures" / filename
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)


def main():
    manual = load_labels("holdout_results_manual_judgments.json")
    judge = load_labels("holdout_results_judgments.json")
    if manual.keys() != judge.keys():
        raise ValueError("The manual and AI judgment files must cover the same turns.")

    pass_rates, counts, kappas = [], [], []
    for metric in METRICS:
        manual_verdicts = [manual[turn][metric]["verdict"] for turn in manual]
        judge_verdicts = [judge[turn][metric]["verdict"] for turn in manual]
        passed = manual_verdicts.count("pass")
        applicable = passed + manual_verdicts.count("fail")
        pass_rates.append(passed / applicable if applicable else None)
        counts.append(f"{passed}/{applicable}" if applicable else "N/A")
        kappas.append(kappa(manual_verdicts, judge_verdicts))

    plot_bars(
        "How the assistant answered", "Manual review of 36 holdout turns  ·  Counts exclude N/A",
        "Pass rate", pass_rates, counts, "manual-pass-rates.png", percent=True,
    )
    plot_bars(
        "Gemini vs. manual review", "Same 36 turns  ·  N/A treated as a verdict",
        "Cohen’s κ", kappas, [f"{value:.3f}" if value is not None else "N/A" for value in kappas],
        "judge-agreement.png",
    )


if __name__ == "__main__":
    main()
