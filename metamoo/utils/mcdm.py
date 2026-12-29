"""Rank discrete alternatives. Criteria are minimized unless marked as benefits."""

import numpy as np


def _inputs(pop_objs, weights=None, benefit=None):
    x = np.asarray(pop_objs, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite decision matrix")
    n = x.shape[1]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0) or not np.isfinite(w).all() or w.sum() == 0:
        raise ValueError("Specify nonnegative weights with positive sum, one per criterion")
    mask = np.zeros(n, dtype=bool) if benefit is None else np.asarray(benefit, dtype=bool)
    if mask.shape != (n,):
        raise ValueError("Specify one benefit flag per criterion")
    return x, w / w.sum(), np.where(mask, 1, -1)


def get_normalize_by_norm(pop_objs):
    norm = np.linalg.norm(pop_objs, axis=0)
    return pop_objs / np.where(norm, norm, 1)


def get_normalize_by_minmax(pop_objs):
    x = np.asarray(pop_objs, dtype=float)
    span = np.ptp(x, axis=0)
    return (x - x.min(axis=0)) / np.where(span, span, 1)


def get_concordance_matrix(matrix, weights=None):
    """Count aligned criteria, or sum their weights when supplied."""
    at_least = matrix[:, None, :] >= matrix[None, :, :]
    result = at_least.sum(axis=2) if weights is None else at_least @ weights
    np.fill_diagonal(result, 0)
    return result


def get_discordance_matrix(matrix):
    normalized = get_normalize_by_minmax(matrix)
    return np.maximum(0, (normalized[None, :, :] - normalized[:, None, :]).max(axis=2))


def _result(x, scores, ranked=False):
    i = np.argmax(scores)
    details = (scores, np.argsort(-scores, kind="stable")) if ranked else (scores,)
    return (i, x[i]), details


def weighted_sum(pop_objs, weights=None, is_benefit_objective=None):
    """Maximize weighted min-max utility."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    return _result(x, get_normalize_by_minmax(sign * x) @ w)


def topsis(pop_objs, weights=None, is_benefit_objective=None):
    """Relative closeness to the ideal in weighted normalized coordinates."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    y = get_normalize_by_norm(x) * sign * w
    best = np.linalg.norm(y - y.max(axis=0), axis=1)
    worst = np.linalg.norm(y - y.min(axis=0), axis=1)
    return _result(x, worst / np.where(best + worst, best + worst, 1))


def ahp(pop_objs, pairwise_matrix=None, is_benefit_objective=None):
    """Estimate criterion weights by row means after column normalization."""
    x, _, _ = _inputs(pop_objs)
    n = x.shape[1]
    pairs = np.ones((n, n)) if pairwise_matrix is None else np.asarray(pairwise_matrix, dtype=float)
    if pairs.shape != (n, n) or np.any(pairs <= 0):
        raise ValueError("Expected a positive square criterion matrix")
    weights = (pairs / pairs.sum(axis=0)).mean(axis=1)
    return weighted_sum(x, weights, is_benefit_objective)


def promethee(pop_objs, weights=None, is_benefit_objective=None):
    """PROMETHEE net flow with linear positive-difference preferences."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    # max(0, a-b) - max(0, b-a) = a-b for each criterion.
    utility = (x * sign) @ w
    return _result(x, (len(x) * utility - utility.sum()) / max(1, len(x) - 1))


def electre(
    pop_objs, weights=None, is_benefit_objective=None, concordance_threshold=0.6, discordance_threshold=0.4
):
    """Rank by count of alternatives outranked under both thresholds."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    y = (x * sign)[:, w > 0]
    outrank = (get_concordance_matrix(y, w[w > 0]) >= concordance_threshold) & (
        get_discordance_matrix(y) <= discordance_threshold
    )
    np.fill_diagonal(outrank, False)
    return _result(x, outrank.sum(axis=1))


def vikor(pop_objs, weights=None, is_benefit_objective=None, v=0.5):
    """Minimize a convex combination of normalized group loss and largest regret."""
    if not 0 <= v <= 1:
        raise ValueError("v must be in [0, 1]")
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    loss = get_normalize_by_minmax(-sign * x) * w
    total, worst = loss.sum(axis=1), loss.max(axis=1)
    q = v * get_normalize_by_minmax(total) + (1 - v) * get_normalize_by_minmax(worst)
    ranks = tuple(np.argsort(a, kind="stable") for a in (q, total, worst))
    i = ranks[0][0]
    return (i, x[i]), (q, *ranks)


def moora(pop_objs, weights=None, is_benefit_objective=None):
    """MOORA ratio system using vector normalization."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    return _result(x, get_normalize_by_norm(x) @ (w * sign), ranked=True)


def gra(pop_objs, weights=None, is_benefit_objective=None):
    """Grey relational grades with distinguishing coefficient 0.5."""
    x, w, sign = _inputs(pop_objs, weights, is_benefit_objective)
    gap = get_normalize_by_minmax(-sign * x)
    return _result(x, (0.5 / (gap + 0.5)) @ w, ranked=True)


def goal_programming(pop_objs, weights=None, goals=None):
    """Select the observed point minimizing weighted absolute goal deviations."""
    x, _, _ = _inputs(pop_objs, weights)
    if np.shape(goals) != (x.shape[1],) or not np.isfinite(goals).all():
        raise ValueError("Provide one finite goal per criterion")
    loss = np.abs(x - goals) @ (np.ones(x.shape[1]) if weights is None else weights)
    i = np.argmin(loss)
    return (i, x[i]), (loss[i],)
