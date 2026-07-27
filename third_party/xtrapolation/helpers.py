"""
Helper functions and configuration for Xtrapolation.

This module provides:
- Configuration models (Pydantic)
- Automatic differentiation utilities (using JAX)
- Random forest weight computation (using adaXT)
- Local polynomial fitting for derivative estimation
- Bound aggregation utilities
"""

import math
from typing import Literal
from scipy.linalg import solve

import numpy as np
from adaXT.criteria import PartialLinear, PartialQuadratic, SquaredError
from adaXT.random_forest import RandomForest
from pydantic import BaseModel, Field


# =============================================================================
# Configuration Models
# =============================================================================


class DerivativeConfig(BaseModel):
    """Configuration for derivative estimation."""

    rf_pars: dict = Field(default_factory=dict)
    num_trees: int = 200
    num_rotate: int = 0
    pen: float = 0.0
    penalize_intercept: bool = False
    smoothed_predictions: bool = False
    no_locpol: bool = True
    criteria: Literal["SquaredError", "PartialLinear", "PartialQuadratic"] = (
        "PartialQuadratic"
    )

    class Config:
        arbitrary_types_allowed = True


class ExtrapolationConfig(BaseModel):
    """Configuration for extrapolation bound computation."""

    nn: int = 1  # Number of nearest neighbors for anchor points
    dist: Literal["rf", "rfnn", "euclidean"] = "rf"
    num_trees: int = 200
    alpha: float = 0.0  # Quantile for derivative bounds
    beta: float = 0.0  # Parameter for quantile-intersection aggregation
    aggregation: Literal[
        "average",
        "intersection",
        "tightest",
        "quantile-intersection",
        "sorted",
        "intersection-corrected",
    ] = "intersection-corrected"
    rf_pars: dict = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


# =============================================================================
# Feature Handling
# =============================================================================


def get_feature_indices(
    d: int, no_xtra_features: list | None = None
) -> tuple[list, list]:
    """
    Compute which features to use for extrapolation.

    Args:
        d: Total number of features
        no_xtra_features: Features to exclude from extrapolation

    Returns:
        Tuple of (xtra_features, no_xtra_features)
    """
    if no_xtra_features is None:
        no_xtra_features = []
    xtra_features = [k for k in range(d) if k not in no_xtra_features]
    return xtra_features, no_xtra_features


# =============================================================================
# Bound Aggregation
# =============================================================================


def aggregate_bounds(
    f_lower: np.ndarray,
    f_upper: np.ndarray,
    method: str,
    weights: np.ndarray | None = None,
    beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate bounds from multiple anchor points.

    Args:
        f_lower: Lower bounds array of shape (num_anchors, num_orders)
        f_upper: Upper bounds array of shape (num_anchors, num_orders)
        method: Aggregation method
        weights: Optional weights for averaging
        beta: Parameter for quantile-intersection

    Returns:
        Aggregated (lower, upper) bounds
    """

    if method == "average":
        if weights is None:
            weights = np.ones((f_lower.shape[0], 1)) / f_lower.shape[0]
        middle = f_lower + f_upper / 2.0
        lower = np.sum(f_lower * weights, axis=0)
        upper = np.sum(f_upper * weights, axis=0)

    elif method == "intersection":
        lower = np.max(f_lower, axis=0)
        upper = np.min(f_upper, axis=0)

    elif method == "tightest":
        ind = np.argmin(f_upper - f_lower, axis=0)
        lower = f_lower[ind, np.arange(len(ind))]
        upper = f_upper[ind, np.arange(len(ind))]

    elif method == "quantile-intersection":
        lower = np.quantile(f_lower, 1 - beta, axis=0)
        upper = np.quantile(f_upper, beta, axis=0)

    elif method == "sorted":
        f_upper_sorted = np.sort(f_upper, axis=0)
        f_lower_sorted = np.sort(f_lower, axis=0)[::-1]
        ind = np.argmax((f_upper_sorted - f_lower_sorted) >= 0, axis=0)
        lower = f_lower_sorted[ind, np.arange(len(ind))]
        upper = f_upper_sorted[ind, np.arange(len(ind))]

    elif method == "intersection-corrected":
        lower = np.max(f_lower, axis=0)
        upper = np.min(f_upper, axis=0)
        # Fix cases where bounds cross
        invalid = upper < lower
        middle = (upper + lower) / 2
        lower[invalid] = middle[invalid]
        upper[invalid] = middle[invalid]

    else:
        raise ValueError(f"Unknown aggregation method: {method}")

    middle = (lower + upper) / 2
    return lower, upper, middle

# =============================================================================
# Anchor Weight Computation
# =============================================================================


def compute_anchor_weights(
    X_transformed: np.ndarray,
    x0_transformed: np.ndarray,
    fval: np.ndarray,
    config: ExtrapolationConfig,
) -> np.ndarray:
    """
    Compute weights for anchor points based on distance method.

    Args:
        X_transformed: Transformed training features
        x0_transformed: Transformed test points
        fval: Function values
        config: Extrapolation configuration

    Returns:
        Weight matrix of shape (n_test, n_train)
    """
    n0, n = x0_transformed.shape[0], X_transformed.shape[0]

    if config.dist in ["rf", "rfnn"]:
        weights = rf_weights_adaXT(
            X_transformed,
            fval,
            Xeval=x0_transformed,
            rf_pars=config.rf_pars,
            num_trees=config.num_trees,
            criteria="SquaredError",
        )

        if config.dist == "rfnn":
            # Keep only top nn neighbors using the upstream current-engine NumPy semantics.
            for i in range(n0):
                nn_max = min(int(np.sum(weights[i, :] > 0)), config.nn)
                top_indices = np.argsort(weights[i, :])[-nn_max:]
                weights[i, :] = 0
                weights[i, top_indices] = 1 / config.nn

    elif config.dist == "euclidean":
        weights = np.zeros((n0, n))
        for i in range(n0):
            distances = np.sum((X_transformed - x0_transformed[i]) ** 2, axis=1)
            top_indices = np.argsort(distances)[: config.nn]
            weights[i, top_indices] = 1 / config.nn
    else:
        raise ValueError(f"Unknown distance method: {config.dist}")

    return weights


# =============================================================================
# Feature Transformation
# =============================================================================


def transform_features_by_gradient(
    derivatives: np.ndarray,
) -> np.ndarray:
    """
    Compute transformation matrix using SVD of gradient matrix.

    Args:
        derivatives: First-order derivatives of shape (n, d_xtra)

    Returns:
        Transformation matrix TT
    """
    mu = derivatives.mean(axis=0)
    _, D, Vt = np.linalg.svd(derivatives - mu[None, :])
    TT = Vt.T * D[None, :]
    return TT


def apply_feature_transform(
    X: np.ndarray,
    TT: np.ndarray,
    xtra_features: list,
    no_xtra_features: list,
) -> np.ndarray:
    """Apply gradient-based transformation to features."""
    X_transformed = X[:, xtra_features] @ TT
    if no_xtra_features:
        X_transformed = np.c_[X_transformed, X[:, no_xtra_features]]
    return X_transformed


# =============================================================================
# Automatic Differentiation (JAX-based)
# =============================================================================


def Dv(f, v: np.ndarray):
    """
    Compute the first-order directional derivative of f in direction v.

    Args:
        f: Function to differentiate. Should accept input of shape (1, d).
        v: Direction vector of shape (d, 1).

    Returns:
        Vectorized function that computes D_v f(x) for each row in x.
    """

    import jax

    def f_along_v(t: float, x: np.ndarray) -> float:
        return f((x + t * v).reshape(1, -1)).reshape(())

    grad_f = jax.grad(f_along_v)

    def directional_derivative(x: np.ndarray) -> float:
        return grad_f(0.0, x.reshape(-1, 1))

    return jax.vmap(directional_derivative, in_axes=0)


def DDv(f, v: np.ndarray):
    """
    Compute the second-order directional derivative of f in direction v.

    Args:
        f: Function to differentiate.
        v: Direction vector of shape (d, 1).

    Returns:
        Vectorized function that computes D_v^2 f(x) for each row in x.
    """

    import jax

    def Dv_along_v(t: float, x: np.ndarray) -> float:
        return Dv(f, v)((x + t * v).reshape(1, -1)).reshape(())

    grad_Dv = jax.grad(Dv_along_v)

    def second_derivative(x: np.ndarray) -> float:
        return grad_Dv(0.0, x.reshape(-1, 1))

    return jax.vmap(second_derivative, in_axes=0)


# =============================================================================
# Random Forest Weight Functions (adaXT-based)
# =============================================================================


_CRITERIA_MAP = {
    "SquaredError": SquaredError,
    "PartialLinear": PartialLinear,
    "PartialQuadratic": PartialQuadratic,
}


def fit_rf_weight_forest(
    X: np.ndarray,
    Y: np.ndarray,
    rf_pars: dict | None = None,
    num_trees: int = 1000,
    criteria: Literal[
        "SquaredError", "PartialLinear", "PartialQuadratic"
    ] = "PartialQuadratic",
) -> RandomForest:
    """Fit the adaXT forest used to construct the authors' forest weights.

    Keeping fitting separate from leaf-hash extraction lets callers compute sufficient statistics
    and sparse target weights without refitting the forest or changing its leaves.
    """
    if criteria not in _CRITERIA_MAP:
        raise ValueError(
            f"Invalid criteria '{criteria}'. Choose from: {list(_CRITERIA_MAP)}"
        )
    rf = RandomForest(
        "Gradient",
        sampling="honest_tree",
        n_estimators=num_trees,
        criteria=_CRITERIA_MAP[criteria],
        **(rf_pars or {}),
    )
    rf.fit(X, np.asarray(Y).flatten())
    return rf


def forest_weighted_raw_quadratic_moments(
    forest: RandomForest,
    Xeval: np.ndarray,
    coordinate: np.ndarray,
    fval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact forest-weighted raw moments from adaXT leaf hashes.

    For every evaluation row this returns ``sum_j w_ij x_j**k`` for ``k=0,...,4``
    and ``sum_j w_ij f_j x_j**k`` for ``k=0,...,2``, where ``w`` is exactly the
    row-scaled forest weight used by :meth:`adaXT.random_forest.RandomForest.predict_weights`.

    adaXT's honest trees retain the prediction-sample indices in each leaf, including repeated
    bootstrap indices.  Iterating those arrays directly is important: a repeated index receives
    the leaf weight repeatedly in adaXT's ``_tree_based_weights`` implementation.  Aggregating a
    leaf once and assigning its seven sufficient statistics to all evaluation rows in that leaf
    avoids every dense ``len(Xeval) x n_train`` tree matrix.
    """
    Xeval = np.ascontiguousarray(Xeval, dtype=float)
    coordinate = np.asarray(coordinate, dtype=float).reshape(-1)
    fval = np.asarray(fval, dtype=float).reshape(-1)
    trees = getattr(forest, "trees", None)
    n_train = getattr(forest, "X_n_rows", None)
    if not trees or n_train is None:
        raise TypeError("leaf-hash moments require a fitted adaXT RandomForest")
    if len(coordinate) != n_train or len(fval) != n_train:
        raise ValueError("coordinate/fval length does not match the fitted forest")

    coordinate_basis = np.empty((n_train, 5), dtype=float)
    coordinate_basis[:, 0] = 1.0
    for power in range(1, 5):
        coordinate_basis[:, power] = (
            coordinate_basis[:, power - 1] * coordinate
        )
    response_basis = coordinate_basis[:, :3] * fval[:, None]

    moments = np.zeros((len(Xeval), 5), dtype=float)
    response_moments = np.zeros((len(Xeval), 3), dtype=float)
    for tree in trees:
        evaluation_leaves = tree.predict_leaf(Xeval)
        support_leaves = tree.predict_leaf(None)
        for leaf_id, evaluation_indices in evaluation_leaves.items():
            support_indices = support_leaves.get(leaf_id)
            if support_indices is None or len(support_indices) == 0:
                continue
            support_indices = np.asarray(support_indices, dtype=np.intp)
            evaluation_indices = np.asarray(evaluation_indices, dtype=np.intp)
            leaf_scale = 1.0 / len(support_indices)
            # Advanced indexing intentionally retains duplicate honest-sample indices.
            leaf_moments = np.sum(
                coordinate_basis[support_indices] * leaf_scale, axis=0
            )
            leaf_response_moments = np.sum(
                response_basis[support_indices] * leaf_scale, axis=0
            )
            moments[evaluation_indices] += leaf_moments
            response_moments[evaluation_indices] += leaf_response_moments

    forest_scale = 1.0 / len(trees)
    moments *= forest_scale
    response_moments *= forest_scale
    return moments, response_moments


def predict_rf_weights_sparse(
    forest: RandomForest, X: np.ndarray
) -> list[dict[int, float]]:
    """Return exact positive forest weights as one sparse dictionary per target.

    The accumulation follows adaXT's implementation: within each tree every occurrence of an
    honest-sample index adds ``1 / leaf_size`` (so bootstrap duplicates are not collapsed), tree
    rows are summed, and the result is divided by the number of trees.  Only leaves reached by the
    supplied targets are visited and no target-by-training matrix is allocated.
    """
    X = np.ascontiguousarray(X, dtype=float)
    trees = getattr(forest, "trees", None)
    n_train = getattr(forest, "X_n_rows", None)
    if not trees or n_train is None:
        raise TypeError("sparse weights require a fitted adaXT RandomForest")

    rows: list[dict[int, float]] = [dict() for _ in range(len(X))]
    for tree in trees:
        target_leaves = tree.predict_leaf(X)
        support_leaves = tree.predict_leaf(None)
        for leaf_id, target_indices in target_leaves.items():
            support_indices = support_leaves.get(leaf_id)
            if support_indices is None or len(support_indices) == 0:
                continue
            leaf_scale = 1.0 / len(support_indices)
            # Build the tree's leaf row first, matching adaXT's repeated ``+= val`` operation.
            leaf_weights: dict[int, float] = {}
            for support_index in support_indices:
                index = int(support_index)
                leaf_weights[index] = leaf_weights.get(index, 0.0) + leaf_scale
            for target_index in target_indices:
                row = rows[int(target_index)]
                for support_index, tree_weight in leaf_weights.items():
                    row[support_index] = (
                        row.get(support_index, 0.0) + tree_weight
                    )

    forest_scale = 1.0 / len(trees)
    for row in rows:
        for support_index in row:
            row[support_index] *= forest_scale
    return rows


def _authors_top_rfnn_indices(
    sparse_row: dict[int, float], n_train: int, nn: int
) -> np.ndarray:
    """Apply upstream's positive-count and full-row ``np.argsort`` semantics.

    A unique cutoff is resolved from the sparse positive support. If an equal-weight group
    straddles that cutoff, NumPy's default quicksort can retain a non-obvious subset based on the
    full row layout. In that case only, materialize one length-``n_train`` row and run the exact
    upstream expression. A target-by-training matrix is never formed.
    """
    positive_items = [
        (index, weight) for index, weight in sparse_row.items() if weight > 0
    ]
    n_anchor = min(len(positive_items), nn)
    if n_anchor == 0:
        raise RuntimeError("rfnn forest returned no positive-weight anchor")
    if n_anchor == len(positive_items):
        return np.sort(
            np.fromiter(
                (index for index, _ in positive_items),
                dtype=np.intp,
                count=n_anchor,
            )
        )

    indices = np.fromiter(
        (index for index, _ in positive_items),
        dtype=np.intp,
        count=len(positive_items),
    )
    values = np.fromiter(
        (weight for _, weight in positive_items),
        dtype=float,
        count=len(positive_items),
    )
    cutoff = np.partition(values, len(values) - n_anchor)[len(values) - n_anchor]
    above = indices[values > cutoff]
    tied = indices[values == cutoff]
    needed_from_tie = n_anchor - len(above)
    if needed_from_tie == len(tied):
        return np.sort(np.concatenate((above, tied)))

    dense_row = np.zeros(n_train, dtype=float)
    dense_row[indices] = values
    return np.sort(np.argsort(dense_row)[-n_anchor:])


def predict_rfnn_anchor_indices_sparse(
    forest: RandomForest, X: np.ndarray, nn: int
) -> list[np.ndarray]:
    """Return the authors' RF-nearest anchor indices without dense weight rows."""
    if nn < 1:
        raise ValueError("nn must be positive")
    rows = predict_rf_weights_sparse(forest, X)
    return [
        _authors_top_rfnn_indices(row, forest.X_n_rows, nn)
        for row in rows
    ]


def rf_weights_adaXT(
    X: np.ndarray,
    Y: np.ndarray,
    Xeval: np.ndarray | None = None,
    rf_pars: dict | None = None,
    num_trees: int = 1000,
    criteria: Literal[
        "SquaredError", "PartialLinear", "PartialQuadratic"
    ] = "PartialQuadratic",
    batch_size: int | None = None,
) -> np.ndarray:
    """
    Compute random forest weights using adaXT.

    Args:
        X: Training features of shape (n, d).
        Y: Training responses of shape (n,).
        Xeval: Optional evaluation points of shape (m, d).
        rf_pars: Additional random forest parameters.
        num_trees: Number of trees in the forest.
        criteria: Splitting criteria.
        batch_size: If provided, process predictions in batches to reduce memory.
                    Recommended: 500-1000 for large datasets.

    Returns:
        Weight matrix of shape (n_eval, n_train) where each row sums to 1.
    """
    rf = fit_rf_weight_forest(
        X,
        Y,
        rf_pars=rf_pars,
        num_trees=num_trees,
        criteria=criteria,
    )

    def predict_weights_batched(X_eval: np.ndarray | None) -> np.ndarray:
        """Predict weights in batches to reduce memory usage."""
        if X_eval is None:
            return rf.predict_weights(scale=True)
        if batch_size is None or X_eval.shape[0] <= batch_size:
            return rf.predict_weights(X_eval, scale=True)

        n_eval = X_eval.shape[0]
        n_train = X.shape[0]
        weight_mat = np.zeros((n_eval, n_train))

        for start_idx in range(0, n_eval, batch_size):
            end_idx = min(start_idx + batch_size, n_eval)
            weight_mat[start_idx:end_idx, :] = rf.predict_weights(
                X_eval[start_idx:end_idx, :], scale=True
            )

        return weight_mat

    return predict_weights_batched(Xeval)


def fit_derivatives_adaXT(
    X: np.ndarray,
    Y: np.ndarray,
    Xeval: np.ndarray | None = None,
    rf_pars: dict | None = None,
    num_trees: int = 1000,
    criteria: Literal[
        "SquaredError", "PartialLinear", "PartialQuadratic"
    ] = "PartialQuadratic",
) -> np.ndarray:
    """
    Estimate derivatives using adaXT's gradient forest.

    Args:
        X: Features of shape (n, d).
        Y: Responses of shape (n,).
        rf_pars: Additional random forest parameters.
        num_trees: Number of trees.
        criteria: Splitting criteria.

    Returns:
        Derivative estimates at each training point.
    """
    rf = fit_rf_weight_forest(
        X,
        Y,
        rf_pars=rf_pars,
        num_trees=num_trees,
        criteria=criteria,
    )

    return rf.predict(X) if Xeval is None else rf.predict(Xeval)


def _unpenalized_quadratic_rows(
    fval: np.ndarray,
    coordinate: np.ndarray,
    anchor_coordinate: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Solve independent weighted quadratic fits for a batch of anchor rows.

    With ``pen=0`` the authors' global RFLocPol system is block diagonal. Each row here is exactly
    one of its 3-by-3 normal-equation blocks; batching changes storage and evaluation order only.
    The returned columns are the raw polynomial coefficients ``beta_0, beta_1, beta_2``.
    """
    fval = np.asarray(fval, dtype=float).reshape(-1)
    coordinate = np.asarray(coordinate, dtype=float).reshape(-1)
    anchor_coordinate = np.asarray(anchor_coordinate, dtype=float).reshape(-1)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(anchor_coordinate), len(coordinate)):
        raise ValueError(
            "weight shape does not match anchor/support coordinates: "
            f"{weights.shape} != {(len(anchor_coordinate), len(coordinate))}"
        )

    difference = coordinate[None, :] - anchor_coordinate[:, None]
    weighted_response = weights * fval[None, :]
    power_value = np.ones_like(difference)
    moments = []
    response_moments = []
    for power in range(5):
        moments.append(np.einsum("bi,bi->b", weights, power_value))
        if power < 3:
            response_moments.append(
                np.einsum("bi,bi->b", weighted_response, power_value)
            )
        power_value *= difference

    n_batch = weights.shape[0]
    gram = np.empty((n_batch, 3, 3), dtype=float)
    for row in range(3):
        for col in range(3):
            gram[:, row, col] = moments[row + col]
    rhs = np.stack(response_moments, axis=1)
    return np.linalg.solve(gram, rhs[..., None])[..., 0]


def _unpenalized_quadratic_from_raw_moments(
    raw_moments: np.ndarray,
    raw_response_moments: np.ndarray,
    anchor_coordinate: np.ndarray,
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Translate raw moments and solve each weighted least-squares quadratic.

    Full-rank normal equations retain the direct solve used by the paper-era code. If a local
    coordinate has fewer than three independent polynomial values, the least-squares argmin is
    non-unique; that block uses its canonical Moore-Penrose minimum-norm solution. Rank is
    determined by ``sigma > 3 * eps(float64) * sigma_max``, NumPy's standard square-3x3 tolerance.
    """
    raw_moments = np.asarray(raw_moments, dtype=float)
    raw_response_moments = np.asarray(raw_response_moments, dtype=float)
    anchor = np.asarray(anchor_coordinate, dtype=float).reshape(-1)
    if raw_moments.shape != (len(anchor), 5):
        raise ValueError("raw coordinate moments must have shape (n_anchor, 5)")
    if raw_response_moments.shape != (len(anchor), 3):
        raise ValueError("raw response moments must have shape (n_anchor, 3)")

    anchor2 = anchor * anchor
    anchor3 = anchor2 * anchor
    anchor4 = anchor2 * anchor2
    centered = np.empty_like(raw_moments)
    centered[:, 0] = raw_moments[:, 0]
    centered[:, 1] = raw_moments[:, 1] - anchor * raw_moments[:, 0]
    centered[:, 2] = (
        raw_moments[:, 2]
        - 2.0 * anchor * raw_moments[:, 1]
        + anchor2 * raw_moments[:, 0]
    )
    centered[:, 3] = (
        raw_moments[:, 3]
        - 3.0 * anchor * raw_moments[:, 2]
        + 3.0 * anchor2 * raw_moments[:, 1]
        - anchor3 * raw_moments[:, 0]
    )
    centered[:, 4] = (
        raw_moments[:, 4]
        - 4.0 * anchor * raw_moments[:, 3]
        + 6.0 * anchor2 * raw_moments[:, 2]
        - 4.0 * anchor3 * raw_moments[:, 1]
        + anchor4 * raw_moments[:, 0]
    )

    centered_response = np.empty_like(raw_response_moments)
    centered_response[:, 0] = raw_response_moments[:, 0]
    centered_response[:, 1] = (
        raw_response_moments[:, 1]
        - anchor * raw_response_moments[:, 0]
    )
    centered_response[:, 2] = (
        raw_response_moments[:, 2]
        - 2.0 * anchor * raw_response_moments[:, 1]
        + anchor2 * raw_response_moments[:, 0]
    )

    gram = np.empty((len(anchor), 3, 3), dtype=float)
    for row in range(3):
        for col in range(3):
            gram[:, row, col] = centered[:, row + col]

    singular_values = np.linalg.svd(gram, compute_uv=False)
    rank_rtol = float(3.0 * np.finfo(np.float64).eps)
    rank_tolerance = rank_rtol * singular_values[:, :1]
    ranks = np.sum(singular_values > rank_tolerance, axis=1)
    full_rank = ranks == 3
    coefficients = np.empty_like(centered_response)
    if np.any(full_rank):
        coefficients[full_rank] = np.linalg.solve(
            gram[full_rank], centered_response[full_rank, :, None]
        )[..., 0]

    deficient = ~full_rank
    if np.any(deficient):
        deficient_gram = gram[deficient]
        u, values, vh = np.linalg.svd(deficient_gram, full_matrices=False)
        inverse_values = np.zeros_like(values)
        retained = values > rank_tolerance[deficient]
        np.divide(1.0, values, out=inverse_values, where=retained)
        projected_rhs = np.einsum(
            "bij,bj->bi",
            np.swapaxes(u, 1, 2),
            centered_response[deficient],
        )
        coefficients[deficient] = np.einsum(
            "bij,bj->bi",
            np.swapaxes(vh, 1, 2),
            inverse_values * projected_rhs,
        )

    if diagnostics is not None:
        diagnostics["total_local_quadratics"] = (
            diagnostics.get("total_local_quadratics", 0) + len(anchor)
        )
        diagnostics["rank_deficient_local_quadratics"] = (
            diagnostics.get("rank_deficient_local_quadratics", 0)
            + int(np.count_nonzero(deficient))
        )
        rank_counts = diagnostics.setdefault("rank_counts", [0, 0, 0, 0])
        for rank in range(4):
            rank_counts[rank] += int(np.count_nonzero(ranks == rank))
        diagnostics["rank_tolerance_relative"] = rank_rtol
        diagnostics["rank_deficient_solver"] = "Moore-Penrose minimum-norm"
    return coefficients


def fit_order1_locpol_streamed(
    X: np.ndarray,
    fval: np.ndarray,
    xtra_features: list[int],
    *,
    rf_pars: dict | None,
    num_trees: int,
    criteria: Literal["SquaredError", "PartialLinear", "PartialQuadratic"],
    diagnostics: dict | None = None,
) -> np.ndarray:
    """Fit paper RFLocPol order-one derivatives without materializing an ``n x n`` matrix.

    A separate paper ``rfpoly-e_j`` forest is fit for each extrapolation coordinate. Per-leaf raw
    coordinate/response moments are assigned to the training anchors using adaXT leaf hashes, then
    translated to anchor-centered moments before independent 3-by-3 solves. This specialization is
    valid only for the predeclared paper-era ``pen=0`` configuration; callers enforce that contract.
    """
    X = np.asarray(X, dtype=float)
    fval = np.asarray(fval, dtype=float).reshape(-1)
    if X.ndim != 2 or len(X) != len(fval):
        raise ValueError("X/fval shape mismatch")

    n, d = X.shape
    derivatives = np.empty((2, n, len(xtra_features)), dtype=float)
    derivatives[0, :, :] = fval[:, None]

    for output_col, feature in enumerate(xtra_features):
        var_order = np.array([feature] + [j for j in range(d) if j != feature])
        X_forest = X[:, var_order]
        forest = fit_rf_weight_forest(
            X_forest,
            fval,
            rf_pars=rf_pars,
            num_trees=num_trees,
            criteria=criteria,
        )
        coordinate = X[:, feature]
        raw_moments, raw_response_moments = (
            forest_weighted_raw_quadratic_moments(
                forest, X_forest, coordinate, fval
            )
        )
        coefficients = _unpenalized_quadratic_from_raw_moments(
            raw_moments,
            raw_response_moments,
            coordinate,
            diagnostics=diagnostics,
        )
        derivatives[1, :, output_col] = coefficients[:, 1]

    return derivatives


# =============================================================================
# Local Polynomial Fitting
# =============================================================================


def penalized_locpol(
    fval: np.ndarray,
    v: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray,
    degree: int,
    pen: float = 0.0,
    penalize_intercept: bool = False,
    approximate: bool = False,
) -> np.ndarray:
    """
    Fit local polynomials with optional smoothness penalty.
    Args:
        fval: Function values of shape (n,).
        v: Direction vector of shape (d, 1) for directional derivatives.
        X: Features of shape (n, d).
        weights: Weight matrix of shape (n, n).
        degree: Polynomial degree.
        pen: Penalty strength for smoothness regularization.
        penalize_intercept: Whether to include intercept in the penalty.
    Returns:
        Derivative matrix of shape (n, degree+1).
    """
    v = v.reshape(-1, 1)
    n = X.shape[0]
    dd = degree + 1

    if approximate and n > 1000:
        # Split into groups of size < 1000
        num_groups = (n // 1000) + 1
        indices = np.random.permutation(n)
        groups = np.array_split(indices, num_groups)

        # Accumulate predictions and counts
        deriv_sum = np.zeros((n, dd))

        for g, group_idx in enumerate(groups):
            # Fit on this group
            X_train = X[group_idx, :]
            fval_train = fval[group_idx]
            weights_train = weights[np.ix_(group_idx, group_idx)]

            coefs = _fit_locpol(
                fval_train, v, X_train, weights_train, degree, pen, penalize_intercept
            )
            deriv_sum[group_idx] += coefs * np.array(
                [math.factorial(k) for k in range(dd)]
            )

            # Predict on all other groups
            for h, other_idx in enumerate(groups):
                if g == h:
                    continue
                X_test = X[other_idx, :]
                weights_pred = weights[np.ix_(other_idx, group_idx)]

                deriv_pred = locpol_predict_derivmat(
                    coefs, weights_pred, X_train, X_test, v, degree
                )
                deriv_sum[other_idx, :] += deriv_pred

        return deriv_sum / len(groups)

    coefs = _fit_locpol(fval, v, X, weights, degree, pen, penalize_intercept)
    deriv_mat = coefs * np.array([math.factorial(k) for k in range(dd)])
    return deriv_mat


def _fit_locpol(
    fval: np.ndarray,
    v: np.ndarray,
    X: np.ndarray,
    weights: np.ndarray,
    degree: int,
    pen: float,
    penalize_intercept: bool,
) -> np.ndarray:
    """Fit local polynomial and return raw coefficients (not scaled by factorial)."""
    n = X.shape[0]
    dd = degree + 1
    if penalize_intercept:
        pen_list = list(range(0, dd))
    else:
        pen_list = list(range(1, dd))

    # Precompute X.dot(v) once instead of n times in loop
    Xv = X.dot(v)

    # Precompute these outside the loop
    powers = np.arange(dd)
    sqrt_weights = np.sqrt(weights)
    fval_col = fval.reshape(-1, 1)

    DDmat = np.zeros((n * dd, n * dd))
    DYmat = np.zeros((n * dd, 1))

    for i in range(n):
        Wi = sqrt_weights[i, :].reshape(-1, 1)
        diff = (Xv - Xv[i]).reshape(-1, 1)
        Di = (diff ** powers) * Wi

        start = i * dd
        end = (i + 1) * dd
        DDmat[start:end, start:end] = Di.T @ Di
        DYmat[start:end, :] = Di.T @ (fval_col * Wi)

    # Build Z^2 directly since we need kron(A.T @ A, Z @ Z)
    Z_sq_diag = np.zeros(dd)
    for kk in pen_list:
        fact_k = math.factorial(kk)
        Z_sq_diag[kk] = fact_k * fact_k
    Z_sq = np.diag(Z_sq_diag)

    # Use kron(A.T @ A, Z @ Z) instead of kron(A, Z).T @ kron(A, Z)
    # This avoids computing and multiplying two large matrices
    weight_diff = np.diag(np.sum(weights, axis=1)) - weights
    ATA = weight_diff.T @ weight_diff
    penmat = pen * np.kron(ATA, Z_sq)

    B = solve(DDmat + penmat, DYmat, assume_a="pos")
    coefs = B.reshape(n, -1)
    return coefs


def locpol_predict(
    coefs: np.ndarray,
    weights: np.ndarray,
    Xtrain: np.ndarray,
    Xtest: np.ndarray,
    v: np.ndarray,
    degree: int,
) -> np.ndarray:
    """
    Predict using fitted local polynomials.

    Args:
        coefs: Coefficients from penalized_locpol, shape (n_train, degree+1).
        weights: Weight matrix of shape (n_test, n_train).
        Xtrain: Training features of shape (n_train, d).
        Xtest: Test features of shape (n_test, d).
        v: Direction vector of shape (d, 1).
        degree: Polynomial degree.

    Returns:
        Predictions of shape (n_test,).
    """
    dd = degree + 1
    XXv = Xtest.dot(v) - (Xtrain.dot(v)).T  # (n_test, n_train)
    D = (XXv[..., None] ** np.arange(dd) * coefs).sum(axis=2)
    return (D * weights).sum(axis=1)


def locpol_predict_derivmat(
    coefs: np.ndarray,
    weights: np.ndarray,
    Xtrain: np.ndarray,
    Xtest: np.ndarray,
    v: np.ndarray,
    degree: int,
) -> np.ndarray:
    """
    Predict using fitted local polynomials.

    Args:
        coefs: Coefficients from penalized_locpol, shape (n_train, degree+1).
        weights: Weight matrix of shape (n_test, n_train).
        Xtrain: Training features of shape (n_train, d).
        Xtest: Test features of shape (n_test, d).
        v: Direction vector of shape (d, 1).
        degree: Polynomial degree.

    Returns:
        Predicted derivatives of shape (n_test, degree+1).
    """
    dd = degree + 1
    ntest = Xtest.shape[0]
    deriv_mat = np.zeros((ntest, dd))
    XXv = Xtest.dot(v) - (Xtrain.dot(v)).T  # (n_test, n_train)

    for k in range(dd):
        fact_coefs = np.array(
            [math.factorial(j) // math.factorial(j - k) for j in range(k, dd)]
        )
        exponents = np.arange(dd - k)
        D = (XXv[..., None] ** exponents * coefs[:, k:] * fact_coefs).sum(axis=2)
        deriv_mat[:, k] = (D * weights).sum(axis=1)

    return deriv_mat
