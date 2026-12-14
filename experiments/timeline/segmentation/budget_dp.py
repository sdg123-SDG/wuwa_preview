"""Budgeted temporal coverage under a minimum gap, exact dynamic programming.
Candidate positions are all internal seconds. No rounding of predictions.
"""

from common import *
from joint import aux, support, choose_rule
from episode_score import *
from order import learn, infer
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
import argparse


def max_cover(s, budgets, radius=10, power=1.5, peak=0.2, gap=12):
    # Nonnegative time evidence. Reward each second at most once, even with two nearby proposals.
    assert gap > radius >= 1 and min(budgets) > 0
    n = len(s)
    K = max(budgets)
    idx = np.arange(n)
    prob = (np.maximum(0.0, s).astype("f8") + 1.0e-10) ** power
    w = np.linspace(-1.0, 1.0, 2 * radius + 1)
    kernel = (1.0 - peak) * (1.0 - 0.3 * abs(w))
    kernel[radius] += peak * len(kernel)
    credit = np.convolve(prob, kernel, mode="same")
    credit[[0, -1]] = -1.0e32
    doubles = []
    for dist in range(gap, 2 * radius + 1):
        shared = np.minimum(kernel[dist:], kernel[:-dist])
        # For a new proposal t, the common evidence spans [t-R,t-dist+R].
        correction = np.zeros(n, "f8")
        for j, weight in enumerate(shared):
            correction[radius - j :] += weight * prob[: n - radius + j]
        doubles.append((dist, correction))
    prev = credit.copy()
    back = np.zeros((K + 1, n), np.int32)
    safe = max(2 * radius + 1, gap)
    result = {}
    for step in range(1, K + 1):
        if step > 1:
            opt = np.full(n, -1.0e31)
            pred = np.full(n, -1, np.int32)
            prefix = np.maximum.accumulate(prev)
            indices = np.maximum.accumulate(np.where(prev == prefix, idx, -1))
            opt[safe:] = prefix[:-safe]
            pred[safe:] = indices[:-safe]
            for dist, correction in doubles:
                added = prev[:-dist] - correction[dist:]
                active = added > opt[dist:]
                pred[dist:][active] = idx[:-dist][active]
                opt[dist:][active] = added[active]
            prev = opt + credit
            back[step] = pred
        if step in budgets:
            j = int(np.argmax(prev))
            cuts = []
            assert prev[j] > -1.0e20
            for k in range(step, 0, -1):
                cuts.append(j)
                j = back[k, j]
            cuts = np.asarray(cuts[::-1])
            assert np.all(np.diff(cuts) >= gap) and 0 < cuts[0] and cuts[-1] < n - 1
            result[step] = cuts
    return result


def check():
    rng = np.random.default_rng(82)
    for radius, gap in ((3, 5), (3, 7), (10, 12)):
        n = gap * 3 + 5
        K = 3
        for i in range(3):
            x = rng.uniform(size=n)
            found = max_cover(x, [K], radius=radius, power=1.5, peak=0.2, gap=gap)[K]

            def obj(seq):
                dist = np.abs(np.arange(n)[:, None] - np.asarray(seq)).min(1)
                w = (dist <= radius) * (0.8 * (1.0 - 0.3 * (dist / radius))) + (dist == 0) * (
                    0.2 * (2 * radius + 1)
                )
                return np.dot(w, (x + 1.0e-10) ** 1.5)

            maximum = max(
                obj(c) for c in combinations(range(1, n - 1), K) if np.min(np.diff(c)) >= gap
            )
            assert abs(obj(found) - maximum) < 1e-6, (obj(found), maximum)
    print("DP verified against enumeration", flush=True)


OPTIONS = dict(
    smooth=(5, 1.0, 0.1),
    narrow=(5, 2.0, 0.15),
    tolerant=(10, 1.3, 0.15),
    balanced=(10, 2.0, 0.30),
    wide=(10, 1.0, 0.05),
    sharp=(10, 3.0, 0.45),
    center=(8, 1.8, 0.16),
)


def one(job):
    prefix, tag, source, v = job
    dest = ROOT / "coverage" / prefix / tag / source
    path = ROOT / "joint" / prefix / tag / source / v
    z = dict(np.load(path / "scores.npz"))
    meta = read(path / "out.json")
    tr, val = split(v)
    assert meta["val"] == val and tuple(meta["train"]) == tr
    q = z["valid_p"]
    p = z["p"]
    f = aux(prefix, meta["streams"], v, True)
    valid_s = support(q, f, meta["key"][0])[0]
    selections = {}
    scores = {}
    options = {"raw": (z["natural"], z["equal"], z["valid_cuts"])}
    cuts = [len(z["natural"]), BUDGET[v]]
    K = len(z["valid_cuts"])
    for name, vals in OPTIONS.items():
        pred = max_cover(z["score"], cuts, *vals)
        vc = max_cover(valid_s, [K], *vals)[K]
        options[name] = (pred[cuts[0]], pred[cuts[1]], vc)
    results = {}
    tr_prior = learn(tr)
    criterion = {key: cutscore(val, x[2]) for key, x in options.items()}
    best = max(options, key=lambda k: criterion[k]["F10"])
    options["valid"] = options[best]
    for name, (nat, budget, vc) in options.items():
        selected_t = infer(p, nat, tr_prior, "duration")
        selected_e = infer(p, budget, tr_prior, "duration")
        m = dict(
            natural=cutscore(v, nat),
            equal=cutscore(v, budget),
            topic=topic_score(v, selected_t),
            topic_equal=topic_score(v, selected_e),
            raw=topic_score(v, p.argmax(1)),
        )
        results[name] = m
        save(
            dest / name / v / "scores.npz",
            natural=nat,
            equal=budget,
            topic=selected_t,
            topic_equal=selected_e,
            valid_cuts=vc,
        )
    dump(
        dest / "byfold" / (v + ".json"),
        dict(train=tr, valid=val, test=v, metrics=results, winner=best, validation=criterion),
        True,
    )
    return v, results


if __name__ == "__main__":
    check()
    prefix, tag = sys.argv[1:3]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for source in sys.argv[3:]:
            s = dict(pool.map(one, [(prefix, tag, source, v) for v in VERS]))
            for k in s[VERS[0]]:
                finish(
                    ROOT / "coverage" / prefix / tag / source / k,
                    {v: s[v][k] for v in VERS},
                    source + " " + k,
                )
