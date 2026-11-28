"""Expanding-window walk-forward splits, purged per pair by each label's own end date.

Timeline (post-formation only; everything <= formation_end is used solely to fit the
hedge ratio and ARMA/GARCH params and never appears in train, val or test):

    formation | initial train block | fold 0 test | fold 1 test | ... | fold K-1 test
              |<-- train/val pool for fold k = every post-formation date before its test block -->

Purging: a label at t looks at that pair's next H observations, ending on
``label_end`` (= t+H in that pair's own series). A decision is only used for
training if its label_end is strictly before the validation block, and only for
validation if its label_end is strictly before the test block. Using each pair's own
label_end (instead of counting H days on a shared calendar) means gaps in one pair's
data can't let a training label reach a later block's prices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    k: int
    train_start: pd.Timestamp  # first post-formation date
    val_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def walk_forward_folds(
    calendar: pd.DatetimeIndex,
    formation_end: pd.Timestamp,
    *,
    n_folds: int,
    val_fraction: float,
    initial_train_fraction: float,
) -> List[Fold]:
    """Split post-formation dates into an initial train block + ``n_folds`` test blocks.

    Fold k trains on every post-formation decision before its test block (expanding
    window); the last ``val_fraction`` of those dates is the validation block used
    for early stopping.
    """
    if not 0 < initial_train_fraction < 1:
        raise ValueError("initial_train_fraction must be in (0, 1)")
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be in (0, 1)")
    cal = pd.DatetimeIndex(sorted(set(calendar)))
    post = cal[cal > pd.Timestamp(formation_end)]
    n_init = int(len(post) * initial_train_fraction)
    test_dates = post[n_init:]
    if n_init < 40 or len(test_dates) < n_folds * 20:
        raise ValueError(
            f"post-formation period too short ({len(post)} days) for an initial "
            f"train block + {n_folds} test folds"
        )
    folds: List[Fold] = []
    for k, blk in enumerate(np.array_split(np.arange(len(test_dates)), n_folds)):
        test_start, test_end = test_dates[blk[0]], test_dates[blk[-1]]
        pool = post[post < test_start]
        n_val = max(int(len(pool) * val_fraction), 1)
        folds.append(Fold(k, post[0], pool[-n_val], test_start, test_end))
    return folds


def fold_masks(dates: np.ndarray, label_ends: np.ndarray, fold: Fold):
    """Boolean masks (train, val, test) over decisions for one fold.

    ``dates`` are decision dates, ``label_ends`` the matching per-pair label end
    dates (``WindowSet.label_ends``). Test is selected by decision date only, since
    test labels are never used for fitting.
    """
    d = pd.DatetimeIndex(dates)
    e = pd.DatetimeIndex(label_ends)
    train = (d >= fold.train_start) & (d < fold.val_start) & (e < fold.val_start)
    val = (d >= fold.val_start) & (d < fold.test_start) & (e < fold.test_start)
    test = (d >= fold.test_start) & (d <= fold.test_end)
    return np.asarray(train), np.asarray(val), np.asarray(test)
