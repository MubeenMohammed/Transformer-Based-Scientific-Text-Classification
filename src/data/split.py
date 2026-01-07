"""
Train/val/test splitting with fixed random seed (mirrors the notebook).
"""
from __future__ import annotations

from typing import List, Tuple
from sklearn.model_selection import train_test_split

def split_indices(n: int, test_size: float = 0.2, val_size: float = 0.1, seed: int = 42):
    """
    Returns (train_idx, val_idx, test_idx).

    We first split off test, then split remaining into train/val.
    val_size is fraction of the original dataset (approx).
    """
    indices = list(range(n))
    train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed, shuffle=True)
    # convert val_size to fraction of remaining
    val_frac_of_train = val_size / (1.0 - test_size)
    train_idx, val_idx = train_test_split(train_idx, test_size=val_frac_of_train, random_state=seed, shuffle=True)
    return train_idx, val_idx, test_idx

def subset(lst: List, idxs: List[int]) -> List:
    return [lst[i] for i in idxs]
