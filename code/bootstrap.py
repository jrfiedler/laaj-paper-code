import numpy as np
import pandas as pd
from typing import Callable


def bootstrap_indices(
    index: pd.Index,
    blocks: pd.Series | None = None,
    sample_strategy: str = "single_draw",
    num_iter: int = 5000,
    seed: int | None = None,
) -> np.ndarray:
    """Generate bootstrap indices

    Args:
        index: Index of the original data (e.g., DataFrame index).
        blocks: Series indicating block membership for each row in the data.
        sample_strategy: Strategy for sampling when `blocks` is not None. Options are:
            - "single_draw": draw one index per resampled cluster
            - "cluster": keep all indices for each resampled cluster (standard cluster bootstrap)
            - "hierarchical": resample indices within each resampled cluster
        num_iter: Number of bootstrap iterations (number of sets of indices to generate).
        seed: Random seed for reproducibility.

    Returns:
        A 2D array containing the indices for each bootstrap sample.
        Shape is
        - (num_iter, n) if `blocks` is None (standard iid bootstrap)
        - (num_iter, n_blocks) if `sample_strategy` is "single_draw"
        - (num_iter, n_blocks * k) if `sample_strategy` is "cluster" or "hierarchical"
    """
    if index.isna().any():
        raise ValueError("Index contains 'missing' values, which is not allowed.")
    if blocks is not None:
        if len(blocks) != len(index) or not blocks.index.equals(index):
            raise ValueError("`blocks.index` must match `index`")

    rng = np.random.default_rng(seed)
    n = len(index)

    if blocks is None:
        return rng.integers(0, n, size=(num_iter, n))

    block_values = blocks.values
    unique_blocks = np.unique(block_values)
    n_blocks = len(unique_blocks)
    block_positions = [np.where(block_values == b)[0] for b in unique_blocks]
    block_sizes = np.array([len(p) for p in block_positions])

    # Outer: resample n_blocks block slots with replacement
    outer = rng.integers(0, n_blocks, size=(num_iter, n_blocks))  # (num_iter, n_blocks)

    if sample_strategy == "single_draw":
        max_k = int(block_sizes.max())
        # Pad each block's positions to length max_k (padding value won't be accessed)
        block_pos_padded = np.zeros((n_blocks, max_k), dtype=int)
        for b, positions in enumerate(block_positions):
            block_pos_padded[b, :len(positions)] = positions

        # For each (iter, slot), draw one position uniformly from the selected block
        block_sizes_outer = block_sizes[outer]              # (num_iter, n_blocks)
        inner_idx = rng.integers(0, block_sizes_outer)      # (num_iter, n_blocks)
        return block_pos_padded[outer, inner_idx]           # (num_iter, n_blocks)

    elif sample_strategy == "cluster":
        if len(set(block_sizes)) > 1:
            raise ValueError(
                "sample_strategy='cluster' requires balanced blocks "
                "(all blocks must have the same size)."
            )
        k = int(block_sizes[0])
        block_pos_arr = np.array(block_positions)      # (n_blocks, k)
        return block_pos_arr[outer].reshape(num_iter, n_blocks * k)

    elif sample_strategy == "hierarchical":
        if len(set(block_sizes)) > 1:
            raise ValueError(
                "sample_strategy='hierarchical' requires balanced blocks "
                "(all blocks must have the same size)."
            )
        k = int(block_sizes[0])
        block_pos_arr = np.array(block_positions)                    # (n_blocks, k)
        selected = block_pos_arr[outer]                              # (num_iter, n_blocks, k)
        inner = rng.integers(0, k, size=(num_iter, n_blocks, k))
        return np.take_along_axis(selected, inner, axis=2).reshape(num_iter, n_blocks * k)

    else:
        raise ValueError(
            f"Unknown sample_strategy: {sample_strategy!r}. "
            "Choose 'single_draw', 'cluster', or 'hierarchical'."
        )


def bootstrap_data(
    data: pd.DataFrame,
    indices: np.ndarray,
    columns: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Pre-expand bootstrap samples into arrays of shape (num_iter, n_per_sample).

    Args:
        data: Original DataFrame.
        indices: 2D integer array of shape (num_iter, n_per_sample) from bootstrap_indices().
        columns: Columns to include. Defaults to all columns.

    Returns:
        Dict mapping column name -> numpy array of shape (num_iter, n_per_sample).
    """
    cols = columns if columns is not None else list(data.columns)
    return {col: data[col].to_numpy()[indices] for col in cols}


def bootstrap_stats(
    data: pd.DataFrame,
    indices: np.ndarray,
    stat_func: Callable[[dict[str, np.ndarray]], np.ndarray],
    columns: list[str] | None = None,
) -> np.ndarray:
    """Compute bootstrap statistics for all iterations at once.

    Args:
        data: Original DataFrame.
        indices: 2D integer array of shape (num_iter, n_per_sample) from bootstrap_indices().
        stat_func: Function taking dict[str, np.ndarray] of shape (num_iter, n) and
            returning np.ndarray of shape (num_iter,).
        columns: Columns to pass to stat_func. Defaults to all columns.

    Returns:
        1D array of shape (num_iter,) containing the statistic for each bootstrap sample.
    """
    return stat_func(bootstrap_data(data, indices, columns=columns))


def percentile_ci(
    bootstrap_stats: np.ndarray,
    alpha: float = 0.05
) -> tuple[float, float]:
    """Compute percentile confidence interval from bootstrap statistics

    Args:
        bootstrap_stats: Array of bootstrap statistics.
        alpha: Significance level for the confidence interval (default is 0.05 for a 95% CI).
    Returns:
        A tuple containing the lower and upper bounds of the confidence interval.
    """
    lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
    upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
    return lower, upper


def jackknife_block_stats(
    data: pd.DataFrame,
    blocks: pd.Series,
    stat_func: Callable[[dict[str, np.ndarray]], np.ndarray],
    columns: list[str] | None = None,
) -> np.ndarray:
    """Compute leave-one-block-out jackknife statistics for BCa CIs.

    For each block b, computes stat_func on all rows except those in block b.
    Requires balanced blocks (all blocks the same size), which is guaranteed
    when used alongside sample_strategy='cluster'.

    Args:
        data: Original DataFrame.
        blocks: Series indicating block membership for each row, indexed like data.
        stat_func: Function taking dict[str, np.ndarray], where each array has shape
            (n_blocks, (n_blocks-1)*k) — n_blocks leave-one-block-out samples, each
            containing (n_blocks-1)*k observations — and returning np.ndarray of shape
            (n_blocks,). Same signature as the stat_func passed to bootstrap_stats.
        columns: Columns to pass to stat_func. Defaults to all columns.

    Returns:
        1D array of shape (n_blocks,) with the jackknife statistic for each left-out block.
    """
    block_values = blocks.values
    unique_blocks = np.unique(block_values)
    all_positions = np.arange(len(data))
    indices = np.array([all_positions[block_values != b] for b in unique_blocks])
    return stat_func(bootstrap_data(data, indices, columns))


def bca_ci(
    bootstrap_stats: np.ndarray,
    point_estimate: float,
    jackknife_stats: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute BCa (bias-corrected and accelerated) confidence interval.

    Corrects for both bias (z0) and skewness (acceleration a) in the bootstrap
    distribution. The jackknife unit should match the bootstrap resampling unit:
    use block-level jackknife with the cluster bootstrap.

    Args:
        bootstrap_stats: Array of bootstrap statistics.
        point_estimate: The statistic computed on the original data.
        jackknife_stats: Leave-one-unit-out jackknife statistics, shape (n_units,).
        alpha: Significance level (default 0.05 for a 95% CI).

    Returns:
        Tuple (lower, upper) of the BCa confidence interval.
    """
    from scipy.stats import norm

    # Bias correction: proportion of bootstrap stats strictly below the point estimate
    prop = np.clip((bootstrap_stats < point_estimate).mean(), 1e-10, 1 - 1e-10)
    z0 = norm.ppf(prop)

    # Acceleration: estimated from block-level jackknife influence values
    n = len(jackknife_stats)
    L = (n - 1) * (jackknife_stats.mean() - jackknife_stats)
    a_den = 6.0 * np.sum(L**2) ** 1.5
    a = float(np.sum(L**3) / a_den) if a_den > 0 else 0.0

    def _adj(z_alpha: float) -> float:
        z_adj = z0 + (z0 + z_alpha) / (1.0 - a * (z0 + z_alpha))
        return float(norm.cdf(z_adj))

    lo = np.percentile(bootstrap_stats, 100.0 * _adj(norm.ppf(alpha / 2)))
    hi = np.percentile(bootstrap_stats, 100.0 * _adj(norm.ppf(1.0 - alpha / 2)))
    return lo, hi
