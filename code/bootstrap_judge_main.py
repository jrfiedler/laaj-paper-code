"""
Estimation and bootstrap inference for LLM judge calibration experiments.

Overview
--------
We compare two base models (Gemma 3, Qwen 2.5) on MMLU-Pro using two LLM
judges (Mistral Large, Gemma 4 31B).  The judge is asked: "Did this student
reason correctly?" (Yes/No).  Because the judge is imperfect we cannot trust
its raw positive rate p_hat directly; two bias-correction estimators are used.

Two phases
----------
**Simulation phase (main results)**
  The intended use case for RG is one where we have ground-truth labels for
  only one model in the calibration set (e.g. Qwen), and we want to use the
  same judge calibration to evaluate a second model (Gemma 3) without paying
  the labelling cost again.  This requires the model-agnostic assumption:
  the judge's sensitivity q1 and specificity q0 are stable across the two
  models.

  Under that assumption, q0 and q1 are estimated once from Qwen's calibration
  labels and applied to both models.  This is called *shared calibration*.

  PPI++ is included for comparison. It does not make the model-agnostic
  assumption — it learns a model-specific λ from each model's calibration set.

**Validation phase (diagnostics)**
  To check whether the model-agnostic assumption is defensible, we compute
  per-model q0/q1/J separately and compare them.  A small J-diff CI centred
  near zero supports the assumption; a large or signed diff is a warning.
  These diagnostics use calibration_point_estimates() and
  boot_calibration_diagnostics(), NOT the main simulation-phase functions.

Estimators
----------
  RG  – Rogan–Gladen (1978), shared calibration (simulation phase):
          θ̂ = clip((p̂ + q̂₀ − 1) / (q̂₀ + q̂₁ − 1), 0, 1)
        q̂₀, q̂₁ estimated from Qwen's calibration labels; p̂ from the
        model-specific test judge scores.

  PPI++ – Power-tuned Prediction-Powered Inference (Angelopoulos et al. 2023):
          θ̂ = Ȳ_cal + λ(p̂_test − p̂_cal)
        λ minimises asymptotic variance; estimated per model from that
        model's calibration set.  No model-agnostic assumption required.

Calibration budget comparison
------------------------------
  naive      – raw judge agreement (no calibration correction);
               0x extra calibration use beyond the test judge outputs.
  rg         – RG, shared calibration (Qwen's q0/q1 for both models);
               1x cost.
  rg_2x      – RG, per-model calibration (each model's own q0/q1);
               2x cost.  Relaxes the model-agnostic assumption; matched
               cost and assumption footprint to ppi_2x.
  ppi_2x     – PPI++ with full calibration set; costs 2× ppi_equal
               because each base model needs its own ground-truth labels.
  ppi_equal  – PPI++ with n/2 calibration questions per model — the
               same total labelling cost as rg.

k values per judge
------------------
  Mistral Large:  k_cali=1, k_test=5
  Gemma 4 31B:    k_cali=1, k_test=1

  Gemma 4 uses k_test=1 everywhere because a pilot sample showed extremely
  consistent responses across temperature=0 runs, making repeated judge
  calls redundant for that model.

Data layout
-----------
get_data() returns:
    {judge_short: {"calibration": DataFrame, "test": DataFrame}}

Each DataFrame has one row per (question_id, run), with columns:
    question_id, run,
    is_correct_gemma, judge_is_pos_gemma,
    is_correct_qwen,  judge_is_pos_qwen

point_estimates() and calibration_point_estimates() return:
    {judge_short: {model: {stat: value, ...}, "diff": {...}}}

boot_stats() returns:
    {"naive": {judge_short: {model: {...}, "diff": {...}}},
     "rg": {judge_short: {model: {...}, "diff": {...}}},
     "ppi_equal": ...,
     "ppi_2x": ...}

boot_calibration_diagnostics() returns:
    {judge_short: {model: {stat: value_or_ci, ...}, "diff": {...}}}
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bootstrap import bootstrap_indices, bootstrap_data


JUDGE_LOOKUP = {
    "mistral": "mistralai__mistral-large-2512",
    "gemma": "google__gemma-4-31b-it",
}


# ---------
# Data functions
# ---------

def munge_df(filepath, model):
    """Load one judge-output JSON and reshape it for merging.

    Parameters
    ----------
    filepath : path-like
        JSON file produced by run_judge.py; a list of records with fields
        question_id, run, is_correct, prediction (and others that are dropped).
    model : str
        Either "gemma" or "qwen" — the base model being judged.

    Returns
    -------
    DataFrame with columns:
        question_id, run,
        is_correct_{model}   (bool, ground-truth label from MMLU-Pro),
        judge_is_pos_{model} (bool, True iff judge said "Yes")
    """
    data = pd.read_json(filepath)[["question_id", "run", "is_correct", "prediction"]]
    data[f"judge_is_pos_{model}"] = (data.prediction == "Yes")
    data = (
        data
        .rename(columns={"is_correct": f"is_correct_{model}"})
        .drop("prediction", axis=1)
    )
    return data


def merge(path_gemma, path_qwen):
    """Merge Gemma-3 and Qwen-2.5 judge-output files into one DataFrame.

    Inner join on (question_id, run) so both models share the same set of
    questions and runs — necessary for computing paired differences.
    """
    gemma = munge_df(path_gemma, "gemma")
    qwen  = munge_df(path_qwen,  "qwen")
    return gemma.merge(qwen, how="inner", on=["question_id", "run"])


def get_data(subject):
    """Load all judge output files for a given MMLU-Pro subject.

    Parameters
    ----------
    subject : str
        MMLU-Pro subject name, e.g. "math", "biology", "engineering".

    Returns
    -------
    dict  {judge_short: {"calibration": DataFrame, "test": DataFrame}}
    """
    dataframes = {}
    outputs_dir = Path(f"../data/judge_outputs_{subject}")
    for judge_short in ["mistral", "gemma"]:
        judge = JUDGE_LOOKUP[judge_short]
        dataframes[judge_short] = {}
        for dataset in ["calibration", "test"]:
            path_gemma = outputs_dir / f"{judge}__{dataset}__gemma__no_options__with_reasoning.json"
            path_qwen  = outputs_dir / f"{judge}__{dataset}__qwen__no_options__with_reasoning.json"
            dataframes[judge_short][dataset] = merge(path_gemma, path_qwen)
    return dataframes


# ---------
# Utility
# ---------

def boot_ci(values, alpha):
    """Equal-tailed percentile bootstrap confidence interval.

    Parameters
    ----------
    values : 1-D array-like
        Bootstrap distribution of a scalar statistic.
    alpha : float
        Coverage level, e.g. 0.95 for a 95% CI.

    Returns
    -------
    ndarray of shape (2,)  [lower, upper]
    """
    return np.quantile(values, [(1 - alpha) / 2, (1 + alpha) / 2])


# ---------
# RG estimator  (simulation phase)
# ---------

def rg_point_estimate(cali, test, model, cali_model="qwen"):
    """Rogan–Gladen point estimate for one (judge, base-model) pair.

    Simulation phase: shared calibration.
    cali_model specifies whose ground-truth labels are used to estimate q0/q1.
    Default "qwen" implements shared-calibration RG (main results).
    Pass cali_model=model only for validation-phase diagnostics — see
    calibration_point_estimates() for the right function for that purpose.

    Parameters
    ----------
    cali, test : DataFrame
        Rows are (question_id, run) pairs.  Must contain columns
        is_correct_{cali_model}, judge_is_pos_{cali_model}, and
        judge_is_pos_{model} (for test).
    model : str
        "gemma" or "qwen" — the base model being evaluated.
    cali_model : str
        "qwen"   (default) — shared calibration: Qwen's labels estimate q0/q1
                             for both models.
        "gemma"  — per-model calibration for Gemma 3 (diagnostic use only).

    Returns
    -------
    dict with keys: p_hat, q0_hat, q1_hat, J_hat, theta_hat, theta

    Note on the diff row
    --------------------
    With shared calibration, both models
    have the same q0/q1, so their theta_hat values differ only through p_hat:
        θ̂_G − θ̂_Q = (p̂_G − p̂_Q) / Ĵ_Q
    Simple subtraction of two shared-calibration estimates therefore gives
    the correct cross-calibration formula without any special casing.
    """
    cali_is_pos  = cali[f"is_correct_{cali_model}"]
    judge_is_pos = cali[f"judge_is_pos_{cali_model}"]

    # q̂₁ = P(judge=1 | truth=1)  (sensitivity)
    q1_hat = judge_is_pos.loc[cali_is_pos].mean()
    # q̂₀ = P(judge=0 | truth=0)  (specificity)
    q0_hat = (~judge_is_pos).loc[~cali_is_pos].mean()

    p_hat     = test[f"judge_is_pos_{model}"].mean()
    theta_hat = np.clip((p_hat + q0_hat - 1) / (q0_hat + q1_hat - 1), 0.0, 1.0)
    theta     = test[f"is_correct_{model}"].mean()   # ground truth (validation only)

    return {
        "p_hat":     p_hat,
        "q0_hat":    q0_hat,
        "q1_hat":    q1_hat,
        "J_hat":     q0_hat + q1_hat - 1,
        "theta_hat": theta_hat,
        "theta":     theta,
    }


def rg_boot_estimate(cali_is_pos, cali_judge_is_pos, test_judge_is_pos, alpha):
    """Rogan–Gladen estimator applied to a batch of bootstrap resamples.

    The caller is responsible for passing the correct calibration arrays.
    For simulation-phase (shared calibration), both models receive Qwen's
    cali_is_pos and cali_judge_is_pos; test_judge_is_pos is model-specific.

    Parameters
    ----------
    cali_is_pos : 2-D bool array, shape (B, n_cali)
        Ground-truth correctness on calibration; Qwen's column for shared cal.
    cali_judge_is_pos : 2-D bool array, shape (B, n_cali)
        Judge positive predictions on calibration; Qwen's column for shared cal.
    test_judge_is_pos : 2-D bool array, shape (B, n_test)
        Judge positive predictions on the test set (model-specific).
    alpha : float
        CI coverage level.

    Returns
    -------
    dict with:
        p_hat, q0_hat, q1_hat, J_hat, theta_hat  — 1-D arrays of length B
        q0_ci, q1_ci, J_ci, theta_ci              — arrays of shape (2,)
    """
    q1_hat    = (cali_judge_is_pos & cali_is_pos).sum(axis=1)   / cali_is_pos.sum(axis=1)
    q0_hat    = (~cali_judge_is_pos & ~cali_is_pos).sum(axis=1) / (~cali_is_pos).sum(axis=1)
    J_hat     = q0_hat + q1_hat - 1
    p_hat     = test_judge_is_pos.mean(axis=1)
    theta_hat = np.clip((p_hat + q0_hat - 1) / (q0_hat + q1_hat - 1), 0.0, 1.0)
    return {
        "p_hat":     p_hat,
        "q0_hat":    q0_hat,
        "q1_hat":    q1_hat,
        "J_hat":     J_hat,
        "theta_hat": theta_hat,
        "q0_ci":     boot_ci(q0_hat, alpha),
        "q1_ci":     boot_ci(q1_hat, alpha),
        "J_ci":      boot_ci(J_hat,  alpha),
        "theta_ci":  boot_ci(theta_hat, alpha),
    }


# ---------
# Validation-phase calibration diagnostics
# ---------

def calibration_point_estimates(cali):
    """Per-model q0/q1/J point estimates for the validation phase.

    Computes RG calibration statistics independently for each base model,
    using that model's own ground-truth labels.  Used to assess whether the
    model-agnostic assumption (same q0/q1 for Gemma 3 and Qwen) is
    defensible before trusting the shared-calibration simulation results.

    Parameters
    ----------
    cali : DataFrame  (already filtered to the desired run count)

    Returns
    -------
    dict  {model: {"q0_hat": ..., "q1_hat": ..., "J_hat": ...}}
    Also includes a "diff" key with Gemma-3-minus-Qwen differences.
    """
    result = {}
    for model in ["gemma", "qwen"]:
        cali_is_pos  = cali[f"is_correct_{model}"]
        judge_is_pos = cali[f"judge_is_pos_{model}"]
        q1_hat = judge_is_pos.loc[cali_is_pos].mean()
        q0_hat = (~judge_is_pos).loc[~cali_is_pos].mean()
        result[model] = {
            "q0_hat": q0_hat,
            "q1_hat": q1_hat,
            "J_hat":  q0_hat + q1_hat - 1,
        }
    result["diff"] = {k: result["gemma"][k] - result["qwen"][k] for k in result["qwen"]}
    return result


# ---------
# PPI++ estimator
# ---------

def _ppi_lam_mean(Y, Yhat, Yhat_unlabeled):
    """Optimal lambda for PPI++ mean estimation.

    Minimises the asymptotic variance of the PPI++ estimator
        θ̂(λ) = mean(Y) + λ · (mean(Ŷ_unlabeled) − mean(Ŷ))

    Formula:
        λ* = Cov(Y, Ŷ) / (Var(Ŷ) + n_cal · Var(Ŷ_unlabeled) / N_test)

    where N_test is the number of test *questions* (not observations).

    IMPORTANT — Yhat_unlabeled must be per-question means, NOT run-level data.
    When k>1 judge runs exist per test question, pass the per-question average
    (length n_test_questions).  Passing k·n_test run-level rows would set
    N = k·n_test, underscaling Var(Ŷ_unlabeled)/N by a factor of k and
    producing a biased (too large) λ.

    When k=1, per-question means and run-level data are identical; no
    distinction is needed.  Gemma 4 always uses k=1.

    Clipped to [0, 1] following the ppi_py convention.
    """
    n   = len(Y)
    N   = len(Yhat_unlabeled)
    cov       = np.cov(Y, Yhat, ddof=1)[0, 1]
    var_lab   = np.var(Yhat,            ddof=1)
    var_unlab = np.var(Yhat_unlabeled,  ddof=1)
    denom = var_lab + n * var_unlab / N
    if denom < 1e-10:
        # Edge case: judge is constant or perfectly deterministic — set λ=1.
        return 1.0
    return float(np.clip(cov / denom, 0.0, 1.0))


def ppi_point_estimate(cali, test, model):
    """PPI++ point estimate for one (judge, base-model) pair.

    Uses per-model calibration (no model-agnostic assumption).  λ is fitted
    from this model's calibration set, so each model gets its own λ.

    For k>1 judge runs on the test set, test judge predictions are averaged
    per question before being passed to _ppi_lam_mean, ensuring N in the
    lambda formula equals the number of test questions, not the number of
    (question, run) pairs.

    Returns
    -------
    dict with keys: theta_hat, theta
    Note: "p_hat" is NOT returned.  Its absence is used elsewhere as a
    signal to distinguish PPI++ from RG results.
    """
    Y              = cali[f"is_correct_{model}"]
    judge_pos_cali = cali[f"judge_is_pos_{model}"]

    # Average over runs so N = n_test_questions in the lambda formula.
    judge_pos_test_avg = (
        test
        .groupby("question_id")[f"judge_is_pos_{model}"]
        .mean()
        .values
    )
    lambda_ppi = _ppi_lam_mean(Y, judge_pos_cali, judge_pos_test_avg)

    # theta_hat: overall mean of per-question averages = run-level mean.
    theta_hat = Y.mean() + lambda_ppi * (judge_pos_test_avg.mean() - judge_pos_cali.mean())
    theta     = test[f"is_correct_{model}"].mean()

    return {
        "theta_hat": theta_hat,
        "theta":     theta,
    }


def ppi_boot_estimate(Y, judge_pos_cali, test_judge_avg, alpha):
    """PPI++ estimator applied to a batch of bootstrap resamples.

    λ is re-estimated from scratch on each bootstrap resample to capture
    its own variability.

    Parameters
    ----------
    Y : 2-D bool array, shape (B, n_cali)
    judge_pos_cali : 2-D bool array, shape (B, n_cali)
    test_judge_avg : 2-D float array, shape (B, n_test_questions)
        Per-question averaged judge predictions on the test set (NOT run-level).
        Each row is one bootstrap resample of the n_test_questions averages.
    alpha : float

    Returns
    -------
    dict with keys: theta_hat (1-D array, length B), theta_ci (shape (2,))
    """
    lambda_ppi = np.array([
        _ppi_lam_mean(Y[i], judge_pos_cali[i], test_judge_avg[i])
        for i in range(Y.shape[0])
    ])
    theta_hat = (
        Y.mean(axis=1)
        + lambda_ppi * (test_judge_avg.mean(axis=1) - judge_pos_cali.mean(axis=1))
    )
    return {
        "theta_hat": theta_hat,
        "theta_ci":  boot_ci(theta_hat, alpha),
    }


def naive_point_estimate(test, model):
    """Naive point estimate for one (judge, base-model) pair.

    Uses the raw fraction of test responses the judge marks as positive.
    This estimates judge agreement p = P(\\hat Z = 1), not true accuracy theta.

    Returns
    -------
    dict with keys: p_hat, theta_hat, theta
    """
    p_hat = test[f"judge_is_pos_{model}"].mean()
    theta = test[f"is_correct_{model}"].mean()
    return {
        "p_hat": p_hat,
        "theta_hat": p_hat,
        "theta": theta,
    }


# ---------
# Runners for point estimates and bootstrap
# ---------

def point_estimates(dataframes, estimator="rg", k_cali=1, k_test=5):
    """Compute point estimates for all (judge, model) pairs.

    Parameters
    ----------
    dataframes : dict
        Output of get_data().
    estimator : str
        "naive" — raw judge agreement, no calibration correction; 0x cost.
        "rg"    — shared calibration (Qwen's q0/q1 for both); 1x cost.
        "rg_2x" — per-model calibration (each model's own q0/q1); 2x cost.
        "ppi"   — PPI++ per-model calibration; 2x cost.
    k_cali : int
        Number of calibration runs to use (run < k_cali).
    k_test : int
        Number of test runs to use (run < k_test).
        Default 5 is correct for Mistral Large.  For Gemma 4 only run=0
        exists, so k_test=5 is harmless (the filter selects run=0 only).

    Returns
    -------
    dict  {judge_short: {model: {stat: value}, "diff": {stat: value}}}

    The "diff" entry is Gemma-3-minus-Qwen for each stat.
    With shared-calibration RG ("rg"), q0/q1/J are identical for both models
    so their diffs are 0; only theta_hat, p_hat, and theta carry information.
        With "rg_2x" and "ppi", q0/q1/J diffs are meaningful.
    """
    estimates = {}
    for judge_short in ["mistral", "gemma"]:
        cali = dataframes[judge_short]["calibration"]
        cali = cali.loc[cali.run < k_cali]
        test = dataframes[judge_short]["test"]
        test = test.loc[test.run < k_test]
        estimates[judge_short] = {}
        for model in ["gemma", "qwen"]:
            if estimator == "naive":
                estimates[judge_short][model] = naive_point_estimate(test, model)
            elif estimator == "rg":
                estimates[judge_short][model] = rg_point_estimate(cali, test, model)
            elif estimator == "rg_2x":
                estimates[judge_short][model] = rg_point_estimate(cali, test, model, cali_model=model)
            else:  # ppi
                estimates[judge_short][model] = ppi_point_estimate(cali, test, model)
        estimates[judge_short]["diff"] = {
            v: estimates[judge_short]["gemma"][v] - estimates[judge_short]["qwen"][v]
            for v in estimates[judge_short]["qwen"]
        }
    return estimates


def boot_data(cali, test, k_cali, k_test, num_boot_iter=10000, seed=None):
    """Generate paired bootstrap resamples of the calibration and test sets.

    Resampling is at the question_id level (cluster bootstrap): all runs for
    a given question are kept together so within-question correlation is
    preserved.  Both base-model columns are resampled with the SAME question
    indices, preserving cross-model correlation for valid diff CIs.

    Parameters
    ----------
    cali, test : DataFrame
    k_cali, k_test : int
        Number of runs to include (run < k).
    num_boot_iter : int
        Bootstrap iterations B.
    seed : int or None
        RNG seed.  Passed to both the cali and test bootstrap_indices calls.
        This does NOT introduce correlation between them: each call seeds its
        own RNG independently and draws from a different population.
        The same seed simply ensures full reproducibility of both arrays.

    Returns
    -------
    cali_boot, test_boot : dict  {column_name: 2-D bool array of shape (B, n)}
    """
    cali = cali.loc[cali.run < k_cali].reset_index(drop=True)
    test = test.loc[test.run < k_test].reset_index(drop=True)
    cali_indices = bootstrap_indices(
        cali.index,
        blocks=cali.question_id,
        sample_strategy="cluster",
        num_iter=num_boot_iter,
        seed=seed,
    )
    test_indices = bootstrap_indices(
        test.index,
        blocks=test.question_id,
        sample_strategy="cluster",
        num_iter=num_boot_iter,
        seed=seed,
    )
    columns   = [col for col in cali.columns if col.startswith(("is_correct", "judge_is_pos"))]
    cali_boot = bootstrap_data(cali, cali_indices, columns=columns)
    test_boot = bootstrap_data(test, test_indices, columns=columns)
    return cali_boot, test_boot


def _boot_test_avg(test, k_test, num_boot_iter=10000, seed=None):
    """Bootstrap per-question averages of test judge predictions (for PPI++).

    Pre-aggregates the test set to per-question means, then bootstraps those
    averages (IID question bootstrap).  This ensures that N in the PPI++
    lambda formula equals the number of test questions, not the number of
    (question, run) pairs.

    With k=1 (Gemma 4), per-question means and run-level values are identical;
    this function is still correct in that case.

    Returns
    -------
    dict  {column_name: 2-D float array of shape (B, n_test_questions)}
    """
    test = test.loc[test.run < k_test]
    judge_cols = [c for c in test.columns if c.startswith("judge_is_pos")]
    test_avg   = test.groupby("question_id")[judge_cols].mean().reset_index()
    avg_indices = bootstrap_indices(
        test_avg.index,
        blocks=test_avg.question_id,
        sample_strategy="cluster",
        num_iter=num_boot_iter,
        seed=seed,
    )
    return bootstrap_data(test_avg, avg_indices, columns=judge_cols)


def boot_stats_per_judge(
    cali,
    test,
    k_cali,
    k_test,
    alpha=0.95,
    num_boot_iter=10000,
    estimator="rg",
    seed=None,
):
    """Bootstrap statistics for one judge across both base models.

    Both models share the same bootstrap indices so that θ̂_G and θ̂_Q on
    each iteration are estimated from the same resampled questions.  This
    preserves the cross-model covariance and gives valid CIs for θ̂_G − θ̂_Q.

    Parameters
    ----------
    cali, test : DataFrame
        Full (unfiltered) data for one judge; k filtering is done internally.
    k_cali, k_test : int
    alpha : float
    num_boot_iter : int
    estimator : str
        "naive" — raw judge agreement, no calibration correction.
        "rg"    — shared calibration (Qwen's q0/q1 applied to both).
        "rg_2x" — per-model calibration (each model's own q0/q1).
        "ppi"   — PPI++ per-model calibration, per-question averaged test.
    seed : int or None

    Returns
    -------
    dict with keys "gemma", "qwen", "diff".

    "gemma"/"qwen" contain the raw bootstrap arrays and CIs from the estimator.
    "diff" contains:
        theta_hat  — bootstrap array of θ̂_G − θ̂_Q
        theta_ci   — CI of the θ difference
    For RG ("rg" and "rg_2x") also:
        q0_hat, q1_hat, J_hat  — bootstrap arrays
        q0_ci, q1_ci, J_ci     — their CIs
        For "rg" these are identical across models (shared calibration);
        for "rg_2x" they differ per model and carry diagnostic information.
    """
    cali_boot, test_boot = boot_data(cali, test, k_cali, k_test, num_boot_iter, seed)
    stats = {}

    if estimator == "naive":
        for model in ["gemma", "qwen"]:
            p_hat = test_boot[f"judge_is_pos_{model}"].mean(axis=1)
            stats[model] = {
                "p_hat": p_hat,
                "theta_hat": p_hat,
                "theta_ci": boot_ci(p_hat, alpha),
            }
        theta_diff = stats["gemma"]["theta_hat"] - stats["qwen"]["theta_hat"]
        stats["diff"] = {
            "theta_hat": theta_diff,
            "theta_ci": boot_ci(theta_diff, alpha),
        }

    elif estimator == "rg":
        # Shared calibration: both models use Qwen's truth labels and judge
        # predictions to estimate q0/q1.  Only p_hat (and thus theta_hat)
        # differs between models.
        for model in ["gemma", "qwen"]:
            stats[model] = rg_boot_estimate(
                cali_boot["is_correct_qwen"],        # shared truth labels
                cali_boot["judge_is_pos_qwen"],      # judge on Qwen's answers
                test_boot[f"judge_is_pos_{model}"],  # judge on this model's test answers
                alpha=alpha,
            )
        # With shared calibration q0/q1 cancel in the diff, so simple
        # subtraction equals the cross-calibration formula.
        theta_diff = stats["gemma"]["theta_hat"] - stats["qwen"]["theta_hat"]
        stats["diff"] = {
            "theta_hat": theta_diff,
            "theta_ci":  boot_ci(theta_diff, alpha),
        }

    elif estimator == "rg_2x":
        # Per-model calibration: each model's own ground-truth labels drive
        # q0/q1 estimation.  Same 2x labelling cost as ppi_2x.
        # Diff uses simple subtraction — no cross-calibration formula applies
        # because q0/q1 differ per model and do not cancel.
        for model in ["gemma", "qwen"]:
            stats[model] = rg_boot_estimate(
                cali_boot[f"is_correct_{model}"],
                cali_boot[f"judge_is_pos_{model}"],
                test_boot[f"judge_is_pos_{model}"],
                alpha=alpha,
            )
        theta_diff = stats["gemma"]["theta_hat"] - stats["qwen"]["theta_hat"]
        stats["diff"] = {
            "theta_hat": theta_diff,
            "theta_ci":  boot_ci(theta_diff, alpha),
        }

    else:  # ppi
        # Per-question averaged test predictions (fixes k>1 lambda bias).
        test_avg_boot = _boot_test_avg(test, k_test, num_boot_iter, seed)
        for model in ["gemma", "qwen"]:
            stats[model] = ppi_boot_estimate(
                cali_boot[f"is_correct_{model}"],
                cali_boot[f"judge_is_pos_{model}"],
                test_avg_boot[f"judge_is_pos_{model}"],
                alpha=alpha,
            )
        theta_diff = stats["gemma"]["theta_hat"] - stats["qwen"]["theta_hat"]
        stats["diff"] = {
            "theta_hat": theta_diff,
            "theta_ci":  boot_ci(theta_diff, alpha),
        }

    return stats


def boot_calibration_diagnostics(
    cali,
    k_cali,
    alpha=0.95,
    num_boot_iter=10000,
    seed=None,
):
    """Validation phase: bootstrap CIs for per-model q0/q1/J.

    Computes per-model RG calibration statistics independently for each base
    model, using that model's own ground-truth labels.  Used to check whether
    the model-agnostic assumption (same q0/q1 for Gemma 3 and Qwen) is
    defensible.

    A diff J-CI that overlaps zero suggests the assumption is reasonable.
    A large or signed diff (especially a large diff in J itself) indicates
    that shared-calibration RG estimates may be biased.

    Parameters
    ----------
    cali : DataFrame  (full, unfiltered)
    k_cali : int
    alpha : float
    num_boot_iter : int
    seed : int or None

    Returns
    -------
    dict  {model: {stat: array_or_ci, ...}, "diff": {...}}
    where model ∈ {"gemma", "qwen"} and stat includes
    q0_hat, q1_hat, J_hat (bootstrap arrays) and q0_ci, q1_ci, J_ci.
    """
    cali = cali.loc[cali.run < k_cali].reset_index(drop=True)
    indices = bootstrap_indices(
        cali.index,
        blocks=cali.question_id,
        sample_strategy="cluster",
        num_iter=num_boot_iter,
        seed=seed,
    )
    cols      = [c for c in cali.columns if c.startswith(("is_correct", "judge_is_pos"))]
    cali_boot = bootstrap_data(cali, indices, columns=cols)

    boot_arrays = {}
    for model in ["gemma", "qwen"]:
        truth      = cali_boot[f"is_correct_{model}"]
        judge_pos  = cali_boot[f"judge_is_pos_{model}"]
        q1 = (judge_pos  &  truth).sum(axis=1)  /   truth.sum(axis=1)
        q0 = (~judge_pos & ~truth).sum(axis=1)  / (~truth).sum(axis=1)
        J  = q0 + q1 - 1
        boot_arrays[model] = {"q0_hat": q0, "q1_hat": q1, "J_hat": J}

    result = {}
    for model in ["gemma", "qwen"]:
        arrs = boot_arrays[model]
        result[model] = {
            "q0_hat": arrs["q0_hat"],
            "q1_hat": arrs["q1_hat"],
            "J_hat":  arrs["J_hat"],
            "q0_ci":  boot_ci(arrs["q0_hat"], alpha),
            "q1_ci":  boot_ci(arrs["q1_hat"], alpha),
            "J_ci":   boot_ci(arrs["J_hat"],  alpha),
        }
    # Diffs
    for key in ["q0_hat", "q1_hat", "J_hat"]:
        diff_arr = boot_arrays["gemma"][key] - boot_arrays["qwen"][key]
        result.setdefault("diff", {})[key]              = diff_arr
        result["diff"][key[:-3] + "ci"]                  = boot_ci(diff_arr, alpha)
    return result


def _pool_ppi_equal(runs, alpha):
    """Pool ppi_equal bootstrap draws across K random half-calibration splits.

    A single random half-split can move the ppi_equal CI substantially (the
    n/2 calibration subset varies in quality across draws).  Pooling all K×B
    bootstrap draws gives a valid percentile CI that accounts for both
    bootstrap sampling variance and calibration-split selection variance.
    The resulting CI is wider than any single-split CI, which honestly
    represents equal-budget uncertainty when the split is not fixed in advance.

    For each (judge, model), the returned theta_hat is the full K×B array of
    pooled draws — a genuine bootstrap distribution, not a scalar summary.
    """
    result = {}
    for judge in ["mistral", "gemma"]:
        result[judge] = {}
        for model in ["gemma", "qwen", "diff"]:
            pooled = np.concatenate([r[judge][model]["theta_hat"] for r in runs])
            result[judge][model] = {
                "theta_hat": pooled,
                "theta_ci":  boot_ci(pooled, alpha),
            }
    return result


def boot_stats(
    dataframes,
    mistral_k_cali=1,
    mistral_k_test=5,
    gemma_k_cali=1,
    gemma_k_test=1,
    alpha=0.95,
    num_boot_iter=10000,
    n_ppi_equal_splits=20,
    seed=None,
):
    """Run bootstrap inference for all methods and both judges.

    Parameters
    ----------
    dataframes : dict
        Output of get_data().
    mistral_k_cali, mistral_k_test : int
        Judge-run counts for Mistral Large (defaults: k_cali=1, k_test=5).
    gemma_k_cali, gemma_k_test : int
        Judge-run counts for Gemma 4 31B (defaults: k_cali=1, k_test=1;
        only one run was collected due to high response consistency in pilot).
    alpha, num_boot_iter : as in boot_stats_per_judge.
    n_ppi_equal_splits : int
        Number of random half-calibration splits to average for ppi_equal.
        Default 20.  rg and ppi_2x are split-independent and always use one
        run; only ppi_equal is averaged.
    seed : int or None
        Master seed.  rg and ppi_2x use it directly.  n_ppi_equal_splits
        child seeds are derived from it via numpy's default_rng so that the
        full computation is reproducible from a single integer.
        Pass seed=None for non-reproducible runs (not recommended for
        results that drive conclusions).

    Returns
    -------
    dict  {"naive": ..., "rg": ..., "rg_2x": ..., "ppi_equal": ..., "ppi_2x": ...}
    Each value is {judge_short: {model: {...}, "diff": {...}}}.

    Calibration budget design
    -------------------------
      naive     : 0x extra calibration use; raw judge agreement baseline.
      rg        : 1x cost, RG shared calibration (Qwen's q0/q1).
      rg_2x     : 2x cost, RG per-model calibration (no model-agnostic
                  assumption); matched cost and assumptions to ppi_2x.
      ppi_2x    : 2x cost, PPI++ per-model calibration.
      ppi_equal : 1x cost, PPI++ with n/2 calibration questions.  Results
                  are averaged over n_ppi_equal_splits random half-splits.
    """
    mistral = dataframes["mistral"]
    gemma   = dataframes["gemma"]

    def run_pair(mistral_cali_i, gemma_cali_i, estimator, run_seed):
        return {
            "mistral": boot_stats_per_judge(
                mistral_cali_i,
                mistral["test"],
                mistral_k_cali,
                mistral_k_test,
                alpha=alpha,
                num_boot_iter=num_boot_iter,
                estimator=estimator,
                seed=run_seed,
            ),
            "gemma": boot_stats_per_judge(
                gemma_cali_i,
                gemma["test"],
                gemma_k_cali,
                gemma_k_test,
                alpha=alpha,
                num_boot_iter=num_boot_iter,
                estimator=estimator,
                seed=run_seed,
            ),
        }

    def make_equal_split(split_seed):
        """Sample n/2 unique question IDs and return filtered calibration DFs."""
        unique_qids = mistral["calibration"].question_id.drop_duplicates()
        cali_qids = set(
            unique_qids.sample(len(unique_qids) // 2, replace=False, random_state=split_seed)
        )
        mistral_eq = (
            mistral["calibration"]
            .loc[mistral["calibration"].question_id.isin(cali_qids)]
            .reset_index(drop=True)
        )
        gemma_eq = (
            gemma["calibration"]
            .loc[gemma["calibration"].question_id.isin(cali_qids)]
            .reset_index(drop=True)
        )
        return mistral_eq, gemma_eq

    mistral_cali = mistral["calibration"]
    gemma_cali   = gemma["calibration"]

    # Derive child seeds for ppi_equal from the master seed so that the full
    # computation is reproducible from a single integer.
    rng = np.random.default_rng(seed)
    ppi_equal_seeds = rng.integers(0, 2**31, size=n_ppi_equal_splits)

    ppi_equal_runs = []
    for s in ppi_equal_seeds:
        mistral_eq, gemma_eq = make_equal_split(int(s))
        ppi_equal_runs.append(run_pair(mistral_eq, gemma_eq, "ppi", int(s)))

    return {
        "naive":     run_pair(mistral_cali, gemma_cali, "naive", seed),
        "rg":        run_pair(mistral_cali, gemma_cali, "rg",    seed),
        "rg_2x":     run_pair(mistral_cali, gemma_cali, "rg_2x", seed),
        "ppi_equal": _pool_ppi_equal(ppi_equal_runs, alpha),
        "ppi_2x":    run_pair(mistral_cali, gemma_cali, "ppi",   seed),
    }
