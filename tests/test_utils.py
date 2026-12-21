import numpy as np

from paperpal.utils import top_k


def test_top_k_returns_best_first():
    assert list(top_k(np.array([0.1, 0.9, 0.5, 0.7]), 3)) == [1, 3, 2]


def test_top_k_larger_than_array():
    assert len(top_k(np.array([0.2, 0.1]), 5)) == 2
