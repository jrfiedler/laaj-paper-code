
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from prettytable import PrettyTable


def display_judge_quality(cali_est, boot_diag):
    """Judge quality table: per-model q0/q1/J point estimates with bootstrap CIs.

    Interleaves a point-estimate row and a CI row for each (judge, model),
    giving a compact layout suitable for the paper.  The diff row shows the
    Gemma-3-minus-Qwen difference; a diff J-CI that excludes zero indicates
    that the model-agnostic assumption is not defensible.

    Parameters
    ----------
    cali_est : dict  {judge_short: {model: {q0_hat, q1_hat, J_hat}}}
        Output of {judge: calibration_point_estimates(cali)}.
    boot_diag : dict  {judge_short: {model: {q0_ci, q1_ci, J_ci, ...}}}
        Output of {judge: boot_calibration_diagnostics(cali, k_cali)}.
    """
    judge_labels = {"mistral": "Mistral Large", "gemma": "Gemma 4 31B"}
    model_labels = {"gemma": "Gemma 3", "qwen": "Qwen 2.5", "diff": "diff"}

    rows_judge, rows_model, rows_q0, rows_q1, rows_J = [], [], [], [], []

    for judge_short, judge_label in judge_labels.items():
        first_judge = True
        for model in ["gemma", "qwen", "diff"]:
            sign = "+" if model == "diff" else ""
            est  = cali_est[judge_short][model]
            diag = boot_diag[judge_short][model]
            # Point estimate row
            rows_judge.append(judge_label if first_judge else "")
            rows_model.append(model_labels[model])
            rows_q0.append(f"{est['q0_hat']:>{sign}6.3f}")
            rows_q1.append(f"{est['q1_hat']:>{sign}6.3f}")
            rows_J.append( f"{est['J_hat']:>{sign}6.3f}")
            first_judge = False
            # CI row
            rows_judge.append("")
            rows_model.append("")
            rows_q0.append(f"[{diag['q0_ci'][0]:>6.3f}, {diag['q0_ci'][1]:>6.3f}]")
            rows_q1.append(f"[{diag['q1_ci'][0]:>6.3f}, {diag['q1_ci'][1]:>6.3f}]")
            rows_J.append( f"[{diag['J_ci'][0]:>6.3f}, {diag['J_ci'][1]:>6.3f}]")

    table = PrettyTable(border=False, header=True)
    table.add_column("judge", rows_judge)
    table.add_column("model", rows_model)
    table.add_column("q0",    rows_q0)
    table.add_column("q1",    rows_q1)
    table.add_column("J",     rows_J)
    print(table)


def display_estimator_comparison(est, boot_vals, models=None):
    """Compare naive, RG, and PPI++ CIs and widths.

    Parameters
    ----------
    est : dict  {judge_short: {model: {theta, ...}}}
        Output of point_estimates(), used for the true theta column and the
        CI coverage check.
    boot_vals : dict  {"naive": ..., "rg": ..., "rg_2x": ..., "ppi_equal": ..., "ppi_2x": ...}
        Full output of boot_stats().
    models : list of str, optional
        Default ["gemma", "qwen", "diff"].

    The boot median θ̂ column shows np.median(theta_hat): the bootstrap median for
    naive/rg/rg_2x/ppi_2x, and the pooled-draw median across K splits × B
    iterations for ppi_equal.  Neither is identical to the point estimate on the observed
    data; use the main-results table for exact point estimates.
    """
    if models is None:
        models = ["gemma", "qwen", "diff"]

    method_labels = {
        "naive": "Naive",
        "rg": "RG",
        "rg_2x": "RG 2x",
        "ppi_equal": "PPI++ 1x",
        "ppi_2x": "PPI++ (2×)",
    }
    judge_labels  = {"mistral": "Mistral Large", "gemma": "Gemma 4 31B"}
    model_labels  = {"gemma": "Gemma 3", "qwen": "Qwen 2.5", "diff": "diff"}

    rows_judge, rows_model, rows_method = [], [], []
    rows_true, rows_est, rows_ci, rows_width, rows_contains = [], [], [], [], []

    for judge_short in ["mistral", "gemma"]:
        judge_name = judge_labels[judge_short]
        for model in models:
            model_name = model_labels[model]
            sign  = "+" if model == "diff" else ""
            theta = est[judge_short][model]["theta"]
            for i, (method, method_label) in enumerate(method_labels.items()):
                stats = boot_vals[method][judge_short][model]
                ci    = stats["theta_ci"]
                width = ci[1] - ci[0]
                rows_judge.append(judge_name if (model == models[0] and i == 0) else "")
                rows_model.append(model_name if i == 0 else "")
                rows_method.append(method_label)
                rows_true.append(f"{theta:>{sign}6.3f}" if i == 0 else "")
                rows_est.append(f"{np.median(stats['theta_hat']):>{sign}6.3f}")
                rows_ci.append(f"[{ci[0]:>6.3f}, {ci[1]:>6.3f}]")
                rows_width.append(f"{width:>5.3f}")
                rows_contains.append("yes" if ci[0] <= theta <= ci[1] else "no")

    table = PrettyTable(border=False, header=True)
    table.add_column("judge",     rows_judge)
    table.add_column("model",     rows_model)
    table.add_column("method",    rows_method)
    table.add_column("theta",     rows_true)
    table.add_column("boot median θ̂", rows_est)
    table.add_column("95% CI",    rows_ci)
    table.add_column("width",     rows_width)
    table.add_column("contains",  rows_contains)
    print(table)


def plot_cis(
    est,
    boot_stats,
    save_to=None,
    fig=None,
    suptitle=None,
    ylabel=True,
    figsize=(6, 3.25),
    methods=("naive", "rg", "rg_2x", "ppi_equal", "ppi_2x"),
):
    method_labels = {
        "naive": "Naive",
        "rg": "RG",
        "rg_2x": "RG 2x",
        "ppi_equal": "PPI++ 1x",
        "ppi_2x": "PPI++ 2×",
    }
    method_colors = {
        "naive": "#4D4D4D",
        "rg": "#C55A11",
        "rg_2x": "#E69138",
        "ppi_equal": "#1F6FB2",
        "ppi_2x": "#6FA8DC",
    }
    yticklabels = [method_labels[m] for m in methods[::-1]]

    fig_passed = (fig is not None)
    if not fig_passed:
        fig, ax = plt.subplots(2, 3, figsize=figsize, sharey=True)
    else:
        ax = fig.subplots(2, 3, sharey=True)

    def make_subplot(theta, judge, model, ax, make_ylabs):
        ax.axvline(theta, linewidth=0.5, c="k", linestyle="--")
        for method_num, method in enumerate(methods):
            ci = boot_stats[method][judge][model]["theta_ci"]
            theta_hat = np.median(boot_stats[method][judge][model]["theta_hat"])
            y = len(methods) - method_num
            ax.plot(ci, [y, y], c=method_colors[method])
            ax.scatter(theta_hat, y, s=20, zorder=3, c=method_colors[method])
        ax.set_yticks(range(1, len(methods) + 1))
        ax.set_ylim(0.5, len(methods) + 0.5)
        if make_ylabs:
            ax.set_yticklabels(yticklabels)

    judge_lookup = {
        "mistral": "Mistral\nLarge",
        "gemma": "Gemma\n4 31B",
    }
    base_lookup = {
        "gemma": "Gemma 3 12B",
        "qwen": "Qwen 2.5 7B",
        "diff": "Difference",
    }
    i = 0
    for judge in ["mistral", "gemma"]:
        judge_name = judge_lookup[judge]
        for base_model in ["gemma", "qwen", "diff"]:
            base_name = base_lookup[base_model]
            theta = est[judge][base_model]["theta"]
            make_ylabs = (i in (0, 3))
            make_subplot(theta, judge, base_model, ax.flat[i], make_ylabs)
            if i in (0, 1, 2):
                ax.flat[i].set_title(base_name, size="large")
            if i in (0, 3) and (ylabel or fig_passed):
                ax.flat[i].set_ylabel(
                    judge_name, rotation=0, size='large', labelpad=30, y=0.5, va="center",
                    alpha=1 if ylabel else 0,
                )
            i += 1

    if fig_passed:
        if suptitle:
            fig.suptitle(suptitle, fontsize="x-large")
    else:
        if suptitle:
            x = 0.62 if ylabel else 0.55
            fig.suptitle(suptitle, fontsize="x-large", x=x, y=0.95)
        plt.tight_layout()

    if save_to is not None:
        save_to = Path(save_to)
        plt.savefig(save_to.with_suffix(".pdf"), bbox_inches="tight")
        plt.savefig(save_to.with_suffix(".png"), bbox_inches="tight")
