"""Pure, label-free word and predicted information capture in automatic chapters."""

from base3 import *
from lexicon import norm
from metrics3 import h, ham

SKIP = (CLASSES.index("无信息"), CLASSES.index("版本名"))


def screen_words(v, tr, *, profile_path=None):
    words = read(UP / f"features/isolated/{v}.json")
    with np.load(UP / f"features/isolated/{v}.npz") as b:
        t = b["t"]
        keep = (~b["sub"]) & (b["local"][:, 10] > 0.45)
        conf = b["local"][:, 10]
    with np.load(
        profile_path
        if profile_path is not None
        else UP / f"transfer/isolated_counts/{v}/{fitname(tr)}.npz"
    ) as z:
        assert tuple(z["train"]) == tuple(tr) and v not in tr and str(z["episode"]) == v
        pp = z["links"].astype("f4")
    pp = pp / pp.sum(1, keepdims=True)
    labs = pp.argmax(1)
    assert len(words) == len(pp) == len(t)
    n = dur(v)
    raw = [set() for _ in range(n)]
    typed = [set() for _ in range(n)]
    imp = [{} for _ in range(n)]
    for i in np.flatnonzero(keep):
        w = norm(words[i])
        c = int(labs[i])
        s = int(t[i])
        if not w:
            continue
        raw[s].add(w)
        typed[s].add((w, c))
        if c in SKIP:
            continue
        val = float(conf[i] * pp[i, c])
        if len(w) == 1:
            val *= 0.55
        imp[s][w] = max(imp[s].get(w, 0.0), val)
    return raw, typed, imp


def bonus_one(t, scores, h0, words, strength):
    n = len(t)
    d = ham(h0[t])
    time = np.abs(t[:, None] - t[None, :])
    z = (scores - scores.mean()) / max(1.0e-5, scores.std())
    taken = []
    covered = {}
    for _ in range(min(n, 3)):
        a = z.copy()
        if taken:
            a -= 0.5 * np.maximum(0.0, 1.0 - d[:, taken].min(1).astype("f8") / 19.0)
            reps = ((d[:, taken] < 10) & (time[:, taken] <= 3)).any(1)
            if (~reps).any():
                a[reps] = -np.inf
            new = np.array(
                [sum(max(0.0, w - covered.get(k, 0.0)) for k, w in words[j].items()) for j in t]
            )
            a += strength * new / (1.0 + new)
        a[taken] = -np.inf
        u = int(np.argmax(a))
        taken.append(u)
        for k, w in words[t[u]].items():
            covered[k] = max(w, covered.get(k, 0.0))
    return taken


def boost(v, q, s, imp, strength):
    return [
        [r["t"][i] for i in bonus_one(np.asarray(r["t"]), s[j], h(v), imp, strength)]
        for r, j in slices(q)
    ]
