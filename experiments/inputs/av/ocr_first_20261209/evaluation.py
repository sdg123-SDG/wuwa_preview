"""Chapter-start scoring with maximum one-to-one matching, then minimum timing error."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


def boundary_score(ref, pred, y, tolerance=10):
    ref, pred = np.asarray(ref, int), np.asarray(pred, int)
    same = y[ref] == y[ref - 1]
    distance = abs(ref[:, None] - pred[None, :])
    ii, jj = linear_sum_assignment(np.where(distance <= tolerance, distance, 1e7))
    matched = ii[distance[ii, jj] <= tolerance]
    tp = len(matched)
    return {
        "f1": 2 * tp / max(1, len(ref) + len(pred)),
        "precision": tp / max(1, len(pred)),
        "recall": tp / max(1, len(ref)),
        "n_true": len(ref),
        "n_pred": len(pred),
        "tp": tp,
        "n_same": int(same.sum()),
        "same_tp": int(same[matched].sum()),
        "same_recall": float(same[matched].sum() / max(1, same.sum())),
    }


def macro_f1(y, pred):
    scores = []
    for c in np.unique(y):  # classes present in the reference episode
        truth, est = y == c, pred == c
        scores.append(2 * (truth & est).sum() / (truth.sum() + est.sum()))
    return float(np.mean(scores))


def peaks(values, threshold, gap):
    return find_peaks(values, height=threshold, distance=gap)[0]


def voted_segments(raw, cuts, classes):
    edges = np.r_[0, cuts, len(raw)]
    refined = raw.copy()
    segments = []
    for a, b in zip(edges, edges[1:]):
        winner = int(np.bincount(raw[a:b], minlength=classes).argmax())
        refined[a:b] = winner
        segments.append({"start": int(a), "end": int(b), "category_id": winner})
    return refined, segments
