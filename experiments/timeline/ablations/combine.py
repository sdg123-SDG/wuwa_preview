"""Joint inference with separately auditable topic and cut predictions.
All stream weights and rules below are fixed or selected on the corresponding validation episode.
"""

from episode_score import *
from timebase import prepost, window
from scipy.stats import rankdata
from scipy.special import softmax
from scipy.ndimage import gaussian_filter1d
import argparse
from functools import lru_cache


def paths(name):
    if name.startswith("/"):
        return Path(name)
    return ROOT / name


def named(prefix, tag):
    # Short names for the registered runs
    if tag.startswith("cut."):
        return ROOT / "cuts" / prefix / tag[4:]
    return ROOT / "deep" / prefix / tag


@lru_cache(maxsize=320)
def load_arrays(root, test):
    path = Path(root) / test
    z = read(path / "out.json")
    tr, val = split(test)
    assert (
        tuple(z["train"]) == tr and z.get("val", z.get("validation")) == val and z["test"] == test
    )
    with np.load(path / "scores.npz") as f:
        a = {k: f[k].astype("f4") for k in ("p", "valid_p", "score", "validation") if k in f.files}
    return a


def averaged(outputs, weights=None):
    return np.average(np.stack(outputs), axis=0, weights=weights).astype("f4")


def standardize(x):
    z = (x - np.median(x)) / max(0.00001, np.quantile(x, 0.965) - np.median(x))
    return np.clip(z, -0.45, 1.7)


def shifted(p):
    # Require both windows to predict different leading topics. Weaker prob. drift is retained.
    out = []
    for r in (5, 11, 19):
        a, b = prepost(p, r)
        diff = 0.5 * abs(a - b).sum(1)
        out.append(diff * (0.22 + 0.78 * (a.argmax(1) != b.argmax(1))))
    return gaussian_filter1d(np.mean(out, axis=0), 1.45)


def topic_path(p, cost=4.5):
    # Potts sequence model. A new topic can start anywhere. No fixed timing grid or episode identity.
    log = np.log(0.004 + np.clip(p, 0.0, 1.0))
    dp = log[0].copy()
    previous = np.zeros((len(p), p.shape[1]), np.int16)
    ids = np.arange(p.shape[1], dtype=np.int16)
    for t, z in enumerate(log[1:], 1):
        k = np.argmax(dp)
        toll = dp[k] - cost
        previous[t] = np.where(dp >= toll, ids, k)
        dp = np.maximum(dp, toll) + z
        dp -= dp.max()
    y = np.empty(len(p), np.int16)
    y[-1] = dp.argmax()
    for t in range(len(y) - 1, 0, -1):
        y[t - 1] = previous[t, y[t]]
    return y


def scores(p, cut, amount, strategy):
    if amount == 0:
        return cut
    shift = shifted(p)
    if strategy == "switch":
        y = topic_path(p, cost=6.0)
        transition = gaussian_filter1d(np.r_[0.0, np.diff(y) != 0].astype(float), 1.5) * 3.7
        change = 0.28 * shift + 0.72 * transition
    elif strategy == "anchor":
        # Prefer strongly supported changes on either side of a chapter, even if a speaker view spans the announcement.
        change = shift**1.45
    else:
        change = shift
    return (cut + amount * change).astype("f4")


def predictions(prefix, topic, cut, test, is_val, branch=None):
    val = split(test)[1]
    name = "valid_p" if is_val else "p"
    key = "validation" if is_val else "score"

    def value(x):
        return load_arrays(str(named(prefix, x) if "/" not in x else paths(x)), test)

    ps = [value(k)[name] for k in topic]
    if branch:
        from branch import proba

        for model in branch:
            ps.append(proba(prefix.split("_")[0], val if is_val else test, split(test)[0], model))
    p = averaged(ps)
    ss = [standardize(value(k)[key]) for k in cut]
    # Allow repetition of a source to express an integer weight.
    r = averaged(ss)
    return p, r


def pipeline(prefix, tag, topic, cut, amount=0.8, strategy="switch", branch=None):
    root = ROOT / "combine" / prefix / tag
    rows = {}
    for test in VERS:
        train, val = split(test)
        p, x = predictions(prefix, topic, cut, test, False, branch)
        q, z = predictions(prefix, topic, cut, test, True, branch)
        candidates = amount if isinstance(amount, list) else [amount]
        recipes = []
        for a in candidates:
            vs = scores(q, z, a, strategy)
            rule = validate_rule(val, vs)
            y, b = annotations(val)
            cuts = natural_cuts(vs, rule)
            metric = boundary_score(b, cuts, y)
            # Separation between topic and cut objectives. Only cut F1 selects a cut policy.
            recipes.append((metric["f1"], a, rule, vs))
        _, amt, rule, vs = max(recipes, key=lambda t: t[0])
        score = scores(p, x, amt, strategy)
        m, arrays = evaluate(test, score, rule, p)
        rows[test] = m
        save(
            root / test / "scores.npz",
            valid_p=q,
            validation=vs,
            unadjusted=x,
            valid_base=z,
            **arrays,
        )
        dump(
            root / test / "out.json",
            dict(
                train=train,
                val=val,
                test=test,
                topic=topic,
                cut=cut,
                branch=branch,
                strategy=strategy,
                weight=amt,
                trials=[r[:3] for r in recipes],
                metrics=m,
            ),
            True,
        )
    return finish(root, rows, tag)


def first(prefix, stems, branch=None, stem=""):
    a, g, t = stems[:3]
    c = "cut.roles"
    u = "cut.ocr"
    for tag, p, w, amt, method in [
        ("asrf_tree", [a], [c], 0.0, "switch"),
        ("asrf_anchor", [a], [c, c, a], 1.4, "switch"),
        ("joint_tree", stems, [c, u], 0.0, "switch"),
        ("joint_three", stems, [c, u, c, u, a, t], 0.85, "anchor"),
        ("joint_switch", stems, [c, u, c, u, a, t], 1.5, "switch"),
        ("joint_strong", stems, [c, u, c, u, a, t], 3.0, "switch"),
        ("joint_valid", stems, [c, u, c, u, a, t], [0.0, 0.50, 1.0, 1.5, 2.5], "switch"),
        ("joint_topic", stems, [c, u], 1.4, "switch"),
    ]:
        pipeline(prefix, stem + tag, p, w, amt, method, branch=branch if len(p) > 1 else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--branch", nargs="+")
    ap.add_argument("--stem", default="")
    a = ap.parse_args()
    first(a.prefix, a.nets, a.branch, a.stem)
