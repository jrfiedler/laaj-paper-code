from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from bootstrap import percentile_ci


EstimatorName = Literal["naive", "rg", "rg_2x", "ppi_1x", "ppi_2x"]


@dataclass
class JudgeSimulationConfig:
    seed: int = 1234
    n_trials: int = 2000
    n_bootstrap: int = 5000
    alpha: float = 0.05

    # Test-data design
    k: int = 1
    theta_a: float = 0.70
    delta: float = 0.10
    n_test: int = 1000

    # Base calibration size. Cost conventions:
    #   RG      : m_cal_base labels total (shared calibration from A)
    #   RG 2x   : m_cal_base labels per model
    #   PPI 1x  : m_cal_base / 2 labels per model
    #   PPI 2x  : m_cal_base labels per model
    m_cal_base: int = 800

    # Optional pooling of multiple random half-calibration splits for PPI++ 1x.
    # Keep 1 by default for tractability; can be increased later if needed.
    n_ppi_1x_splits: int = 1

    # Judge mismatch family.
    #   symmetric:   q0 = q1 = (1 + J) / 2
    #   q1_dominant: q1 > q0 by q1_excess, while preserving J = q0 + q1 - 1
    mismatch_family: Literal["symmetric", "q1_dominant"] = "symmetric"
    q1_excess: float = 0.0

    # Save all bootstrap draws for later histogram / tail analysis.
    store_bootstrap_draws: bool = True


@dataclass
class JudgeSweepConfig:
    j_values: list[float]
    delta_j_values: list[float]
    fixed_delta_j_for_j_sweep: float = 0.0
    fixed_j_a_for_delta_j_sweep: float = 0.6


def q_from_j(
    j_value: float,
    mismatch_family: Literal["symmetric", "q1_dominant"] = "symmetric",
    q1_excess: float = 0.0,
) -> tuple[float, float]:
    """Map judge quality J to a (q0, q1) pair under a chosen mismatch family."""
    if not (0.0 <= j_value <= 1.0):
        raise ValueError(f"J must lie in [0, 1], got {j_value}")

    if mismatch_family == "symmetric":
        q = (1.0 + j_value) / 2.0
        return q, q

    if mismatch_family == "q1_dominant":
        if q1_excess < 0.0:
            raise ValueError(f"q1_excess must be nonnegative for q1_dominant, got {q1_excess}")
        max_excess = 1.0 - j_value
        if q1_excess > max_excess + 1e-12:
            raise ValueError(
                f"q1_excess={q1_excess} is too large for J={j_value}; "
                f"must satisfy q1_excess <= 1 - J = {max_excess}"
            )
        q0 = (1.0 + j_value - q1_excess) / 2.0
        q1 = (1.0 + j_value + q1_excess) / 2.0
        return q0, q1

    raise ValueError(f"Unknown mismatch_family: {mismatch_family}")


def j_pair_from_a_delta(j_a: float, delta_j: float) -> tuple[float, float]:
    """Return (J_A, J_B) with Delta J defined as J_B - J_A."""
    j_b = j_a + delta_j
    if not (0.0 <= j_a <= 1.0):
        raise ValueError(f"J_A must lie in [0, 1], got {j_a}")
    if not (0.0 <= j_b <= 1.0):
        raise ValueError(
            f"J_B = J_A + Delta J must lie in [0, 1], got J_A={j_a}, Delta J={delta_j}, J_B={j_b}"
        )
    return j_a, j_b


def _simulate_truth(theta: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.binomial(1, theta, size=n).astype(bool)


def _simulate_judge_runs(
    truth: np.ndarray,
    q0: float,
    q1: float,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate judge predictions with shape (n, k)."""
    truth = np.asarray(truth, dtype=bool)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    pos = rng.binomial(1, q1, size=(truth.size, k)).astype(bool)
    neg = rng.binomial(1, 1.0 - q0, size=(truth.size, k)).astype(bool)
    return np.where(truth[:, None], pos, neg)


def _ppi_lambda_mean_batch(
    y: np.ndarray,
    yhat: np.ndarray,
    yhat_unlabeled: np.ndarray,
) -> np.ndarray:
    """Vectorized lambda computation for bootstrap batches."""
    n = y.shape[1]
    n_unl = yhat_unlabeled.shape[1]
    if n < 2 or n_unl < 2:
        return np.ones(y.shape[0], dtype=float)

    mean_y = y.mean(axis=1, keepdims=True)
    mean_yhat = yhat.mean(axis=1, keepdims=True)
    mean_unl = yhat_unlabeled.mean(axis=1, keepdims=True)

    cov = ((y - mean_y) * (yhat - mean_yhat)).sum(axis=1) / (n - 1)
    var_lab = ((yhat - mean_yhat) ** 2).sum(axis=1) / (n - 1)
    var_unl = ((yhat_unlabeled - mean_unl) ** 2).sum(axis=1) / (n_unl - 1)

    denom = var_lab + n * var_unl / n_unl
    lam = np.ones_like(denom, dtype=float)
    valid = denom >= 1e-12
    lam[valid] = np.clip(cov[valid] / denom[valid], 0.0, 1.0)
    return lam


def _bootstrap_test_means(
    judge_runs: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-run mean and per-question mean bootstrap test summaries."""
    boot_runs = judge_runs[indices]  # (B, n_test, k)
    p_boot = boot_runs.mean(axis=(1, 2))
    per_question_boot = boot_runs.mean(axis=2)
    return p_boot, per_question_boot


def _rg_bootstrap_draws(
    cal_truth: np.ndarray,
    cal_judge: np.ndarray,
    test_judge_runs: np.ndarray,
    idx_cal: np.ndarray,
    idx_test: np.ndarray,
) -> np.ndarray:
    truth_boot = cal_truth[idx_cal]
    judge_boot = cal_judge[idx_cal]

    pos_counts = truth_boot.sum(axis=1)
    neg_counts = (~truth_boot).sum(axis=1)

    # Smooth degenerate calibration resamples rather than aborting the trial.
    # This matters in low-J / small-calibration regimes, where some bootstrap
    # draws can have no positives or no negatives.
    q1_boot = np.divide(
        (judge_boot & truth_boot).sum(axis=1),
        pos_counts,
        out=np.full(pos_counts.shape, 0.5, dtype=float),
        where=pos_counts > 0,
    )
    q0_boot = np.divide(
        ((~judge_boot) & (~truth_boot)).sum(axis=1),
        neg_counts,
        out=np.full(neg_counts.shape, 0.5, dtype=float),
        where=neg_counts > 0,
    )
    j_boot = q0_boot + q1_boot - 1.0

    p_boot, _ = _bootstrap_test_means(test_judge_runs, idx_test)
    theta_raw = np.divide(
        p_boot + q0_boot - 1.0,
        j_boot,
        out=np.where(p_boot >= 0.5, 1.0, 0.0),
        where=np.abs(j_boot) > 1e-8,
    )
    return np.clip(theta_raw, 0.0, 1.0)


def _ppi_bootstrap_draws(
    cal_truth: np.ndarray,
    cal_judge: np.ndarray,
    test_judge_runs: np.ndarray,
    idx_cal: np.ndarray,
    idx_test: np.ndarray,
) -> np.ndarray:
    y_boot = cal_truth[idx_cal].astype(float)
    yhat_boot = cal_judge[idx_cal].astype(float)
    _, per_question_boot = _bootstrap_test_means(test_judge_runs, idx_test)
    lam_boot = _ppi_lambda_mean_batch(y_boot, yhat_boot, per_question_boot)
    return y_boot.mean(axis=1) + lam_boot * (per_question_boot.mean(axis=1) - yhat_boot.mean(axis=1))


def _estimate_from_bootstrap(
    draws: np.ndarray,
    true_diff: float,
    alpha: float,
) -> dict[str, float]:
    ci_lo, ci_hi = percentile_ci(draws, alpha=alpha)
    estimate = float(np.median(draws))
    wrong_sign = float(np.sign(estimate) != np.sign(true_diff)) if true_diff != 0 else 0.0
    ci_wrong_side = float(
        (true_diff > 0 and ci_hi < 0)
        or (true_diff < 0 and ci_lo > 0)
    )
    return {
        "estimate": estimate,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "ci_width": float(ci_hi - ci_lo),
        "covered": float(ci_lo <= true_diff <= ci_hi),
        "wrong_sign": wrong_sign,
        "ci_wrong_side": ci_wrong_side,
        "abs_error": float(abs(estimate - true_diff)),
        "sq_error": float((estimate - true_diff) ** 2),
    }


def simulate_trial(
    config: JudgeSimulationConfig,
    j_a: float,
    delta_j: float,
    rng: np.random.Generator,
    trial_id: int | None = None,
    sweep_name: str | None = None,
    sweep_value: float | None = None,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Run one Monte Carlo trial for the J / Delta J judge simulation."""
    j_a, j_b = j_pair_from_a_delta(j_a, delta_j)
    q0_a, q1_a = q_from_j(j_a, config.mismatch_family, config.q1_excess)
    q0_b, q1_b = q_from_j(j_b, config.mismatch_family, config.q1_excess)

    theta_a = config.theta_a
    theta_b = float(np.clip(config.theta_a + config.delta, 0.0, 1.0))
    true_diff = theta_b - theta_a

    # Test data
    truth_a_test = _simulate_truth(theta_a, config.n_test, rng)
    truth_b_test = _simulate_truth(theta_b, config.n_test, rng)
    judge_a_test = _simulate_judge_runs(truth_a_test, q0_a, q1_a, config.k, rng)
    judge_b_test = _simulate_judge_runs(truth_b_test, q0_b, q1_b, config.k, rng)

    # Full per-model calibration pools
    truth_a_cal = _simulate_truth(theta_a, config.m_cal_base, rng)
    truth_b_cal = _simulate_truth(theta_b, config.m_cal_base, rng)
    judge_a_cal = _simulate_judge_runs(truth_a_cal, q0_a, q1_a, 1, rng).ravel()
    judge_b_cal = _simulate_judge_runs(truth_b_cal, q0_b, q1_b, 1, rng).ravel()

    # Shared bootstrap resampling indices
    boot_rng = np.random.default_rng(int(rng.integers(1_000_000_000)))
    idx_test = boot_rng.integers(0, config.n_test, size=(config.n_bootstrap, config.n_test))
    idx_a_cal = boot_rng.integers(0, config.m_cal_base, size=(config.n_bootstrap, config.m_cal_base))
    idx_b_cal = boot_rng.integers(0, config.m_cal_base, size=(config.n_bootstrap, config.m_cal_base))

    result_row: dict[str, float] = {
        "trial_id": -1 if trial_id is None else trial_id,
        "sweep_value": np.nan if sweep_value is None else float(sweep_value),
        "J_A": float(j_a),
        "J_B": float(j_b),
        "DeltaJ": float(delta_j),
        "q0_A": float(q0_a),
        "q1_A": float(q1_a),
        "q0_B": float(q0_b),
        "q1_B": float(q1_b),
        "theta_A": float(theta_a),
        "theta_B": float(theta_b),
        "true_diff": float(true_diff),
    }

    bootstrap_records: list[dict[str, object]] = []

    # RG: shared calibration from model A
    p_boot_a, _ = _bootstrap_test_means(judge_a_test, idx_test)
    p_boot_b, _ = _bootstrap_test_means(judge_b_test, idx_test)
    naive_diff_draws = p_boot_b - p_boot_a
    naive_stats = _estimate_from_bootstrap(naive_diff_draws, true_diff, config.alpha)

    rg_draws_a = _rg_bootstrap_draws(truth_a_cal, judge_a_cal, judge_a_test, idx_a_cal, idx_test)
    rg_draws_b = _rg_bootstrap_draws(truth_a_cal, judge_a_cal, judge_b_test, idx_a_cal, idx_test)
    rg_diff_draws = rg_draws_b - rg_draws_a
    rg_stats = _estimate_from_bootstrap(rg_diff_draws, true_diff, config.alpha)

    # RG 2x: separate calibration
    rg2_draws_a = _rg_bootstrap_draws(truth_a_cal, judge_a_cal, judge_a_test, idx_a_cal, idx_test)
    rg2_draws_b = _rg_bootstrap_draws(truth_b_cal, judge_b_cal, judge_b_test, idx_b_cal, idx_test)
    rg2_diff_draws = rg2_draws_b - rg2_draws_a
    rg2_stats = _estimate_from_bootstrap(rg2_diff_draws, true_diff, config.alpha)

    # PPI++ 2x: full per-model calibration
    ppi2_draws_a = _ppi_bootstrap_draws(truth_a_cal, judge_a_cal, judge_a_test, idx_a_cal, idx_test)
    ppi2_draws_b = _ppi_bootstrap_draws(truth_b_cal, judge_b_cal, judge_b_test, idx_b_cal, idx_test)
    ppi2_diff_draws = ppi2_draws_b - ppi2_draws_a
    ppi2_stats = _estimate_from_bootstrap(ppi2_diff_draws, true_diff, config.alpha)

    # PPI++ 1x: same total human-label budget as shared RG via random half-split
    half = config.m_cal_base // 2
    ppi1_split_draws: list[np.ndarray] = []
    for _ in range(config.n_ppi_1x_splits):
        split_idx = rng.choice(config.m_cal_base, size=half, replace=False)
        split_idx = np.sort(split_idx)

        truth_a_half = truth_a_cal[split_idx]
        judge_a_half = judge_a_cal[split_idx]
        truth_b_half = truth_b_cal[split_idx]
        judge_b_half = judge_b_cal[split_idx]

        idx_a_half = boot_rng.integers(0, half, size=(config.n_bootstrap, half))
        idx_b_half = boot_rng.integers(0, half, size=(config.n_bootstrap, half))

        draws_a = _ppi_bootstrap_draws(truth_a_half, judge_a_half, judge_a_test, idx_a_half, idx_test)
        draws_b = _ppi_bootstrap_draws(truth_b_half, judge_b_half, judge_b_test, idx_b_half, idx_test)
        ppi1_split_draws.append(draws_b - draws_a)

    ppi1_diff_draws = np.concatenate(ppi1_split_draws)
    ppi1_stats = _estimate_from_bootstrap(ppi1_diff_draws, true_diff, config.alpha)

    estimator_results = {
        "naive": naive_stats,
        "rg": rg_stats,
        "rg_2x": rg2_stats,
        "ppi_1x": ppi1_stats,
        "ppi_2x": ppi2_stats,
    }

    for estimator, stats in estimator_results.items():
        for key, value in stats.items():
            result_row[f"{estimator}_{key}"] = value

    if config.store_bootstrap_draws:
        for estimator, draws in {
            "naive": naive_diff_draws,
            "rg": rg_diff_draws,
            "rg_2x": rg2_diff_draws,
            "ppi_1x": ppi1_diff_draws,
            "ppi_2x": ppi2_diff_draws,
        }.items():
            bootstrap_records.append(
                {
                    "trial_id": -1 if trial_id is None else trial_id,
                    "sweep_name": sweep_name,
                    "sweep_value": sweep_value,
                    "estimator": estimator,
                    "J_A": float(j_a),
                    "J_B": float(j_b),
                    "DeltaJ": float(delta_j),
                    "true_diff": float(true_diff),
                    "draws": draws,
                }
            )

    return result_row, bootstrap_records


def _run_generic_sweep(
    config: JudgeSimulationConfig,
    sweep_name: str,
    sweep_values: list[float],
    trial_param_fn,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(config.seed)
    rows: list[dict[str, float]] = []
    boot_rows: list[dict[str, object]] = []
    trial_id = 0

    for sweep_value in sweep_values:
        for _ in range(config.n_trials):
            j_a, delta_j = trial_param_fn(float(sweep_value))
            row, trial_boot = simulate_trial(
                config=config,
                j_a=j_a,
                delta_j=delta_j,
                rng=rng,
                trial_id=trial_id,
                sweep_name=sweep_name,
                sweep_value=float(sweep_value),
            )
            rows.append(row)
            boot_rows.extend(trial_boot)
            trial_id += 1

    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def run_j_sweep(
    config: JudgeSimulationConfig,
    j_values: list[float],
    delta_j: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep J_A while holding Delta J fixed."""
    return _run_generic_sweep(
        config=config,
        sweep_name="J_A",
        sweep_values=j_values,
        trial_param_fn=lambda j_a: (j_a, delta_j),
    )


def run_delta_j_sweep(
    config: JudgeSimulationConfig,
    delta_j_values: list[float],
    j_a: float = 0.6,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep Delta J while holding J_A fixed."""
    return _run_generic_sweep(
        config=config,
        sweep_name="DeltaJ",
        sweep_values=delta_j_values,
        trial_param_fn=lambda delta_j: (j_a, delta_j),
    )


def summarize_trials(
    trials: pd.DataFrame,
    sweep_column: str,
) -> pd.DataFrame:
    """Aggregate trial-level results into a tidy summary by estimator."""
    records: list[dict[str, float | str]] = []
    estimators: tuple[EstimatorName, ...] = ("naive", "rg", "rg_2x", "ppi_1x", "ppi_2x")

    for sweep_value, group in trials.groupby(sweep_column, sort=True):
        for estimator in estimators:
            records.append(
                {
                    "sweep_value": float(sweep_value),
                    "estimator": estimator,
                    "coverage": group[f"{estimator}_covered"].mean(),
                    "ci_width": group[f"{estimator}_ci_width"].mean(),
                    "wrong_sign": group[f"{estimator}_wrong_sign"].mean(),
                    "ci_wrong_side": group[f"{estimator}_ci_wrong_side"].mean(),
                    "bias": (group[f"{estimator}_estimate"] - group["true_diff"]).mean(),
                    "rmse": np.sqrt(group[f"{estimator}_sq_error"].mean()),
                }
            )
    return pd.DataFrame(records)


def draws_for_estimator(
    bootstrap_draws: pd.DataFrame,
    estimator: EstimatorName,
    sweep_name: str | None = None,
    sweep_value: float | None = None,
) -> list[np.ndarray]:
    df = bootstrap_draws.loc[bootstrap_draws["estimator"] == estimator]
    if sweep_name is not None:
        df = df.loc[df["sweep_name"] == sweep_name]
    if sweep_value is not None:
        df = df.loc[df["sweep_value"] == sweep_value]
    return df["draws"].tolist()


def histogram_data(
    bootstrap_draws: pd.DataFrame,
    estimator: EstimatorName,
    mode: Literal["all_draws", "trial_median"] = "all_draws",
    sweep_name: str | None = None,
) -> pd.DataFrame:
    """Return tidy data for histogram small multiples.

    Parameters
    ----------
    bootstrap_draws
        DataFrame returned by run_j_sweep() / run_delta_j_sweep().
    estimator
        Which estimator to plot.
    mode
        "all_draws"   -> one row per bootstrap draw
        "trial_median" -> one row per trial, equal to the bootstrap median
    sweep_name
        Optional filter, e.g. "J_A" or "DeltaJ".
    """
    df = bootstrap_draws.loc[bootstrap_draws["estimator"] == estimator].copy()
    if sweep_name is not None:
        df = df.loc[df["sweep_name"] == sweep_name].copy()

    if mode == "trial_median":
        return pd.DataFrame(
            {
                "trial_id": df["trial_id"].to_numpy(),
                "sweep_name": df["sweep_name"].to_numpy(),
                "sweep_value": df["sweep_value"].to_numpy(dtype=float),
                "estimator": estimator,
                "value": [float(np.median(draws)) for draws in df["draws"]],
            }
        )

    if mode == "all_draws":
        frames: list[pd.DataFrame] = []
        for _, row in df.iterrows():
            draws = np.asarray(row["draws"], dtype=float)
            frames.append(
                pd.DataFrame(
                    {
                        "trial_id": row["trial_id"],
                        "sweep_name": row["sweep_name"],
                        "sweep_value": float(row["sweep_value"]),
                        "estimator": estimator,
                        "value": draws,
                    }
                )
            )
        if not frames:
            return pd.DataFrame(columns=["trial_id", "sweep_name", "sweep_value", "estimator", "value"])
        return pd.concat(frames, ignore_index=True)

    raise ValueError(f"Unknown histogram mode: {mode}")
