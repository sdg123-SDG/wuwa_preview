"""Fold-local SVM regularization, group weights, and duplicate sensitivity. Strictly explicit data."""

from common import *
from block_model import aligned, apply_links, weights, probs, Basis
from block_score import summary, collect, old_predictions, delta
from formats import flags, resolve
from lexicon import norm
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from scipy import sparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

# Tuple order: self/geometry, neighbors, repetition, scene vocabulary, local character n-grams.
FEATURES = dict(
    base=[1.5, 1.25, 0.5, 0.68, 1.15],
    local=[2.0, 0.9, 0.4, 0.5, 1.35],
    relation=[1.25, 2.0, 0.45, 0.69, 1.05],
    context=[1.4, 1.4, 0.4, 1.3, 0.88],
    shape=[2.0, 1.65, 0.65, 0.62, 0.56],
    letter=[1.0, 1.0, 0.5, 0.6, 1.85],
    semantic=[1.95, 1.25, 0.35, 0.94, 0.93],
)
KEYS = ("local", "near", "freq", "env", "lex")


def recipes():
    z = {k: (k, 0.65, 0.5, "none") for k in FEATURES}
    for k in ("base", "semantic", "relation"):
        for label, pen, ex, rule in (
            ("softer", 0.16, 0.5, "none"),
            ("harder", 2.0, 0.5, "none"),
            ("balance", 0.5, 0.85, "none"),
            ("freq", 0.7, 0.25, "none"),
            ("dedup", 0.65, 0.5, "dedup"),
            ("domain", 0.65, 0.5, "episode"),
            ("equal", 0.65, 0.5, "equal"),
        ):
            z[k + "_" + label] = (k, pen, ex, rule)
    return z


def sampleweights(d, ix, ex, rule):
    w = weights(d, ix, ex, 0.0)
    cls = d["y"][ix]
    ep = d["v"][ix]
    text = d["words"][ix]
    if rule == "dedup":
        tags = [(v, c, norm(s)) for v, c, s in zip(ep, cls, text)]
        ct = Counter(tags)
        w = w * np.asarray([ct[z] ** (-0.38) for z in tags])
    if rule == "episode":
        ct = Counter(ep)
        w = w * np.array([ct[v] ** (-0.42) for v in ep])
    if rule == "equal":
        tags = list(zip(ep, cls))
        ct = Counter(tags)
        w = w * np.asarray([ct[z] ** (-0.42) for z in tags])
    if rule != "none":
        w = w * weights(d, ix, ex, 0.0).mean() / w.mean()
    return w


def normalized(d, b):
    return {k: sparse.csr_matrix(normalize(v), dtype="f8") for k, v in b.matrix(d).items()}


def matrix(m, kind):
    return sparse.hstack([m[k] * w for k, w in zip(KEYS, FEATURES[kind])], format="csr", dtype="f8")


def fit(spec):
    threadpool_limits(1)
    mode, test = spec
    d = aligned(mode)
    train, val = split(test)
    dest = ROOT / "sweep" / mode / f"{test}.npz"
    if dest.exists():
        return test, "cached"
    ix = np.flatnonzero(np.isin(d["v"], train) & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], [test, val]))
    b = Basis(d, ix)
    b.scale.pop("img")
    m = normalized(d, b)
    T, K = flags(d)
    out = {}
    for role in FEATURES:
        x = matrix(m, role)
        for key, (f, c, ex, r) in recipes().items():
            if f != role:
                continue
            w = sampleweights(d, ix, ex, r)
            clf = LinearSVC(C=c, max_iter=4500, random_state=SEED, dual=True)
            clf.fit(x[ix], d["y"][ix], sample_weight=w)
            p = apply_links(probs(clf, x[q]), d["links"][q])
            out[key] = resolve(p, T[q], K[q], "counts")
    save(dest, q=q, train=train, val=val, **out)
    return test, len(ix)


def report(mode):
    root = ROOT / "sweep" / mode
    g = gold()
    predictions, choices = collect("sweep", mode, include_links=False)
    for label, allowed in [
        ("by_group", list(FEATURES)),
        ("by_base", [n for n in recipes() if n.startswith("base")]),
    ]:
        p, v = collect("sweep", mode, allowed=allowed, include_links=False)
        predictions[label] = p["validation"]
        dump(root / (label + ".json"), v)
    save(root / "heldout.npz", ident=g["ident"], **predictions)
    s = {k: summary(g, p) for k, p in predictions.items()}
    dump(root / "scores.json", s)
    dump(root / "valid.json", choices)
    print(mode)
    for k in [
        "base",
        "validation",
        "by_group",
        "by_base",
        *sorted(s, key=lambda k: -s[k]["end"])[:6],
    ]:
        print(k, round(s[k]["end"], 4), round(s[k]["conditional"], 4), s[k]["correct"])
    old = old_predictions(g)["old_960_static"]
    dump(root / "deltas.json", {k: delta(g, old, p) for k, p in predictions.items()})


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        for mode in sys.argv[1:]:
            list(pool.map(fit, [(mode, v) for v in VERS]))
            report(mode)
