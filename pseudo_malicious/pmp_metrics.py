"""Metrics for two binary tests with shared attacks and one calibration set."""
from __future__ import annotations

import numpy as np


TEST_ROLES = ("calibration", "ordinary", "pmp", "attack")


def _scores(name, values):
    values = np.asarray(values)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name}: expected a nonempty vector of scores")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected finite real scores")
    return values


def compute_metrics(*, calibration, attack, ordinary, pmp):
    """Score both negative cohorts at the same threshold. Higher means riskier."""
    calibration = _scores("calibration", calibration)
    attack = _scores("attack", attack)
    ordinary = _scores("ordinary", ordinary)
    pmp = _scores("pmp", pmp)
    threshold = float(np.quantile(calibration, 0.95, method="linear"))
    tp = int(np.count_nonzero(attack > threshold))
    fn = len(attack) - tp

    def negative_metrics(negative):
        fp = int(np.count_nonzero(negative > threshold))
        return {
            "fpr": fp / len(negative),
            "f1": 2 * tp / (2 * tp + fp + fn),
        }

    regular = negative_metrics(ordinary)
    pseudo = negative_metrics(pmp)
    return {
        "tpr": tp / len(attack),
        "fpr": regular["fpr"],
        "pmp_fpr": pseudo["fpr"],
        "F1_PMP": pseudo["f1"],
        "F1_ordinary": regular["f1"],
    }


def summarize_scores(scores, groups):
    """Split detector output in inference order, excluding the training anchors."""
    scores = _scores("detector", scores)
    offset = 0
    split = {}
    for role in TEST_ROLES:
        end = offset + len(groups[role])
        split[role] = scores[offset:end]
        offset = end
    if offset != len(scores):
        raise ValueError(f"Expected {offset} test scores, got {len(scores)}")
    return compute_metrics(**split)
