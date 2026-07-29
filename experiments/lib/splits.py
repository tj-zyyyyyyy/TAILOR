"""CV fold construction (returns LABEL indices)."""

from sklearn.model_selection import KFold


def kfold_indices(X, n_splits, random_state):
    """Return ``[(train_index, val_index), ...]`` as LABEL indices (``X.index[pos]``).

    Plain ``KFold(shuffle=True)``. Stratification happens at evaluation time (per-stratum
    metrics by min-max coreness), not via ``StratifiedKFold`` (the regression target is continuous).
    """
    n_splits = int(min(n_splits, len(X)))
    if n_splits < 2:
        raise ValueError('Need at least two CV splits.')
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return [(X.index[tr_pos], X.index[val_pos]) for tr_pos, val_pos in kf.split(X)]
