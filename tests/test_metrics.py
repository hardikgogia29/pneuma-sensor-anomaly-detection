"""Unit tests validating CI pipeline and leakage-safe metric logic."""

import math

import numpy as np


def precision_at_recall(labels, scores, target_recall=0.10):
    y = np.asarray(labels, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype=float).reshape(-1)
    positives = int(y.sum())
    if positives == 0:
        return 0.0
    required = max(1, int(math.ceil(target_recall * positives)))
    order = np.argsort(-s, kind="stable")
    y_sorted = y[order]
    s_sorted = s[order]
    ends = np.r_[np.flatnonzero(s_sorted[:-1] != s_sorted[1:]), y.size - 1]
    cum_tp = np.cumsum(y_sorted)[ends]
    idx = int(np.searchsorted(cum_tp, required))
    tp = int(cum_tp[idx])
    return float(tp / (ends[idx] + 1))


def test_precision_at_recall_perfect_ranking():
    labels = [1, 1, 0, 0, 0]
    scores = [0.9, 0.8, 0.3, 0.2, 0.1]
    assert precision_at_recall(labels, scores, target_recall=0.10) == 1.0


def test_precision_at_recall_handles_ties():
    labels = [1, 0, 0, 1]
    scores = [0.5, 0.5, 0.2, 0.1]
    # Tied group at 0.5 contains 1 positive and 1 negative -> precision = 0.5
    assert precision_at_recall(labels, scores, target_recall=0.10) == 0.5
