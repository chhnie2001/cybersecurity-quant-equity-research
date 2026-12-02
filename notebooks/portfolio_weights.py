"""Position-capped, long-only portfolio allocation."""
import numpy as np


def capped_weights(scores, cap):
    """Allocate proportionally with a hard cap; hold infeasible excess in cash."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("scores must be a one-dimensional finite nonnegative array")
    if not np.isfinite(cap) or not 0 < cap <= 1:
        raise ValueError("cap must be in (0, 1]")
    weights = np.zeros_like(scores)
    active = np.arange(len(scores))
    remaining = min(1.0, len(scores) * cap)
    while len(active) and remaining > 0:
        values = scores[active]
        if values.max() > 0:
            values = values / values.max()
            proposed = (values / values.sum()) * remaining
        else:
            proposed = np.full(len(active), remaining / len(active))
        above_cap = proposed > cap
        if not np.any(above_cap):
            weights[active] = proposed
            break
        weights[active[above_cap]] = cap
        remaining = max(0.0, remaining - cap * np.count_nonzero(above_cap))
        active = active[~above_cap]
    return weights
