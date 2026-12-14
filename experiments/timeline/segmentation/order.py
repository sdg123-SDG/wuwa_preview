"""Training-fold program structure priors, applied to predicted intervals only."""

from episode_score import *
from scipy.special import log_softmax
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import argparse


@lru_cache(maxsize=12)
def learn(train):
    # All ordered training chapters, not collapsed runs. This retains same-topic transitions.
    dur = [[] for _ in TOPICS]
    first = np.zeros(NUM)
    last = first.copy()
    front = first.copy()
    jump = np.zeros((NUM, NUM))
    u = first.copy()
    for v in train:
        y, b = annotations(v)
        edges = np.r_[0, b, len(y)]
        labs = y[edges[:-1]]
        secs = np.diff(edges)
        first[labs[0]] += 1
        last[labs[-1]] += 1
        front[labs[labs != IDLE][0]] += 1
        np.add.at(jump, (labs[:-1], labs[1:]), 1)
        for k, s in zip(labs, secs):
            dur[k].append(s)
        np.add.at(u, labs, 1)

    def asprob(x, alpha):
        return (x + alpha) / (x + alpha).sum(-1, keepdims=True)

    med = np.array([np.median(np.log(h)) if h else 3.5 for h in dur])
    sd = np.array([np.std(np.log(h)) if len(h) > 3 else 0.85 for h in dur]).clip(0.55, 1.4)
    return dict(
        first=asprob(first, 0.15),
        start=asprob(front, 0.08),
        last=asprob(last, 0.08),
        trans=asprob(jump, 0.24),
        rate=asprob(u, 1.0),
        med=med,
        sd=sd,
        nstart=front.astype(int),
        nlast=last.astype(int),
    )


def intervals(p, cuts):
    edges = np.r_[0, cuts, len(p)]
    lengths = np.diff(edges)
    means = np.add.reduceat(p.astype("f8"), edges[:-1], axis=0) / lengths[:, None]
    return lengths, means


def viterbi(logp, prior):
    prev = np.zeros(logp.shape, dtype=np.int32)
    phi = logp[0].copy()
    for j in range(1, len(logp)):
        costs = phi[:, None] + prior
        prev[j] = costs.argmax(0)
        phi = logp[j] + costs.max(0)
    ids = np.zeros(len(logp), int)
    ids[-1] = phi.argmax()
    for j in range(len(logp) - 2, -1, -1):
        ids[j] = prev[j + 1, ids[j + 1]]
    return ids


# Tuple entries are the prior strengths for the first content chapter, last chapter, transition, and duration.
METHODS = {
    "none": (0.0, 0.0, 0.0, 0.0),
    "front": (0.85, 0.0, 0.0, 0.0),
    "ends": (0.85, 0.5, 0.0, 0.0),
    "chain": (0.0, 0.0, 0.28, 0.0),
    "flow": (0.8, 0.4, 0.20, 0.0),
    "duration": (0.8, 0.35, 0.25, 0.15),
    "strong": (0.9, 0.5, 0.45, 0.20),
    "weak_chain": (0.7, 0.4, 0.14, 0.09),
}


def infer(p, cuts, trained, key):
    lengths, means = intervals(p, cuts)
    if key == "none":
        return np.repeat(means.argmax(1), lengths)
    if key == "stable_start":
        labs = means.argmax(1)
        # Restrict the rule to a unanimous prior and at least modest posterior evidence.
        j = next((i for i, c in enumerate(labs) if c != IDLE), 0)
        k = trained["nstart"].argmax()
        if np.count_nonzero(trained["nstart"]) == 1 and means[j, k] > 0.04:
            labs[j] = k
        return np.repeat(labs, lengths)
    a, b, c, d = METHODS[key]
    unary = np.log(0.004 + means)
    # Estimate the prefix using predicted standby probability. No manual time offsets are available to the decoder.
    j = next((i for i, val in enumerate(means[:, IDLE]) if val < 0.55), 0)
    unary[j] += a * np.log(trained["start"])
    unary[-1] += b * np.log(trained["last"])
    if c or d:
        weights = np.clip((lengths / 40.0) ** 0.24, 0.62, 1.5)
        weights[j] = 1.0
        center = np.log(0.004 + means)
        unary += (weights[:, None] - 1.0) * center
        x = (np.log(lengths)[:, None] - trained["med"]) / trained["sd"]
        unary += d * (-0.5 * x.clip(-2.5, 2.5) ** 2 - np.log(trained["sd"]))
    logA = np.log(trained["trans"]) - 0.42 * np.log(trained["rate"])[None, :]
    path = viterbi(unary, logA * c)
    return np.repeat(path, lengths)


def analyze(source):
    root = ROOT / source
    methods = [*METHODS, "stable_start"]
    rows = {k: {} for k in [*methods, "validation"]}
    dest = ROOT / "order" / Path(source).relative_to("joint")
    for v in VERS:
        z = dict(np.load(root / v / "scores.npz"))
        tr, val = split(v)
        info = read(root / v / "out.json")
        assert tuple(info["train"]) == tr and info["val"] == val
        prior = learn(tr)
        s = {
            k: topic_score(val, infer(z["valid_p"], z["valid_cuts"], prior, k))["F"]
            for k in methods
        }
        winner = max(s, key=s.get)
        arrays = {}
        for key in rows:
            method = winner if key == "validation" else key
            a = infer(z["p"], z["natural"], prior, method)
            b = infer(z["p"], z["equal"], prior, method)
            rows[key][v] = {
                **info["metrics"],
                "topic": topic_score(v, a),
                "topic_equal": topic_score(v, b),
            }
            arrays[key] = a
            arrays[key + "_equal"] = b
        assert np.array_equal(arrays["none"], z["topic"])
        save(dest / v / "topics.npz", **arrays)
        dump(
            dest / v / "decoder.json",
            dict(
                train=tr,
                val=val,
                test=v,
                choices=s,
                winner=winner,
                source=source,
                parameters={k: m.tolist() for k, m in prior.items()},
            ),
            True,
        )
    out = {}
    hist = history()
    for k, r in rows.items():
        out[k] = dict(metrics=aggregate(r), folds=r, vs_history=compare(r, hist))
    dump(dest / "scores.json", out, True)
    print(source, [(k, round(m["metrics"]["topic"]["F"], 4)) for k, m in out.items()], flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(analyze, sys.argv[1:]))
