"""Shared helpers."""
import numpy as np


def top_k(scores, k):
    """Return the indices of the k highest scores, best first.

    argpartition selects the k largest in O(n) without sorting the whole array;
    only those k are then sorted.
    """
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]
