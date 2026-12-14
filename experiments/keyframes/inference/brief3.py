"""Illustration budgets on inferred candidates. Keep the first pick per chapter; no access to labels."""

from base3 import *
from metrics3 import ham, h
from information3 import screen_words
from scipy.special import expit
from heapq import heappop, heappush

ALL_POLICIES = (
    "one",
    "two",
    "three",
    "predicted",
    "distinct",
    "drop",
    "priority_count",
    "priority_keep",
    "priority_score",
    "priority_diverse",
    "priority_text",
    "priority_focus",
)


def priority(prefix, t, raw, r, k, kind, imp, hh):
    # k=1 buys the second picture and k=2 buys the third picture.
    one = prefix[k]
    count_prob = np.clip(r["count_scores"][k - 1], 0.015, 0.985)
    show_prob = np.clip(r["screen_score"], 0.03, 0.97)
    extra = np.minimum(1, np.min(hh[k, :k]) / 12.0)
    score = raw[one]
    rel = expit(score)
    if kind == "priority_count":
        return count_prob
    if kind == "priority_keep":
        return count_prob * show_prob
    if kind == "priority_score":
        return count_prob * show_prob * rel
    if kind == "priority_diverse":
        return count_prob * show_prob * rel * (0.35 + 0.65 * extra)
    if kind == "priority_focus":
        return show_prob * rel * (0.35 + 0.65 * extra)
    if kind == "priority_text":
        seen = set(w for j in prefix[:k] for w in imp[j])
        g = sum(a for w, a in imp[one].items() if w not in seen)
        return count_prob * show_prob * rel * (0.35 + 0.65 * extra) * (1.0 + g / (1.0 + g))
    raise ValueError(kind)


def allocate(v, rows, scores, top3, kind="priority_keep", budget=None, imp=None):
    if kind == "one":
        return [p[:1] for p in top3]
    if kind == "two":
        return [p[:2] for p in top3]
    if kind == "three":
        return top3
    if kind == "drop":
        return [p if r["keep"] else [] for p, r in zip(top3, rows)]
    if kind == "predicted":
        return [p[: r["budget"]] for p, r in zip(top3, rows)]
    if kind == "distinct":
        out = []
        for r, p in zip(rows, top3):
            use = []
            d = ham(h(v)[p])
            for j, t in enumerate(p):
                if len(use) < r["budget"] and all(d[j, j0] >= 7 for j0 in use):
                    use.append(j)
            out.append([p[j] for j in use])
        return out
    # Finite-increment resource allocation. Pool nonmonotone marginal scores before heap allocation.
    budget = 2 * len(rows) if budget is None else int(budget)
    assert len(rows) <= budget <= sum(len(p) for p in top3)
    curves = []
    heap = []
    out = []
    for (r, j), p in zip(slices(rows), top3):
        raw = dict(zip(r["t"], scores[j]))
        d = ham(h(v)[p])
        curve = [priority(p, r["t"], raw, r, k, kind, imp, d) for k in range(1, len(p))]
        if len(curve) == 2 and curve[0] < curve[1]:
            curve = [sum(curve) * 0.5] * 2
        if curve:
            heappush(heap, (-curve[0], r["j"], 1))
        curves.append(curve)
        out.append([p[0]])
    for _ in range(budget - len(rows)):
        _, i, k = heappop(heap)
        out[i].append(top3[i][k])
        if k < len(curves[i]):
            heappush(heap, (-curves[i][k], i, k + 1))
    assert all(1 <= len(x) <= 3 for x in out) and sum(map(len, out)) == budget
    return out


def inputs(v, root=None):
    root = root or ROOT / "release"
    path = root / f"inferred_trees/v{v}"
    if not path.exists():
        path = root / f"inferred/v{v}"
    rows = read(path / "selections.json")
    with np.load(path / "scores.npz") as z:
        assert np.array_equal(flat(rows), z["t"])
        s = z["trees"].copy()
    return rows, s, [r["top"]["trees"] for r in rows]
