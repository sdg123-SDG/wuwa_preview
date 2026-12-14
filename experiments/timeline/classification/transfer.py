"""Inner and outer episode-exclusion predictions. All blocks of the target are predicted before evaluation."""

from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from timebase import per_sec, nov
from block_model import *
import joblib
import argparse


def load_video(mode, v):
    folder = ROOT / "features" / mode
    z = dict(np.load(folder / (v + ".npz")))
    z["words"] = np.asarray(read(folder / (v + ".json")))
    z["img"] = visual_input(v, len(z["scr"])).astype("f4")[z["t"]]
    return z


def compute_profiles(q, d):
    n = len(d["scr"])
    t = d["t"]
    sub = d["sub"]
    good = (~sub) & (d["local"][:, 10] > 0.45)
    # Both presence and rates. Include the no-information channel.
    maxp = per_sec(t[good], q[good], n)
    sums = per_sec(t[good], q[good], n, "sum")
    means = sums / sums.sum(1, keepdims=True).clip(1)
    lab = per_sec(t[good], np.eye(C, dtype="f4")[q[good].argmax(1)], n, "sum")
    return np.column_stack((maxp, means, np.log1p(lab), per_sec(t, q, n))).astype("f4")


def representation(m, family):
    if family == "ctx":
        from sweep import matrix
        from sklearn.preprocessing import normalize
        from scipy import sparse

        return matrix(
            {k: sparse.csr_matrix(normalize(v), dtype="f8") for k, v in m.items()}, "context"
        )
    if family in ("norm", "counts", "ctx"):
        from block_kernel import normalize_repr

        return normalize_repr(m, "light")
    return stack(m, family)


def fit_svc(mode, family, allowed):
    d = aligned(mode)
    ids = np.flatnonzero(np.isin(d["v"], allowed))
    ix = ids[d["src"][ids] != "bulk"]
    # Exactly matches the survey. Only vocabulary/scaler use unlabelled training boxes from bulk screens.
    x = Basis(d, ix if family in ("norm", "counts", "ctx") else ids)
    if family in ("norm", "counts", "ctx"):
        x.scale.pop("img")
    X = representation(x.matrix(d), family)
    clf = LinearSVC(
        C=0.65,
        random_state=SEED,
        max_iter=4500 if family == "ctx" else 1500,
        dual=True if family == "ctx" else "auto",
    )
    clf.fit(X[ix], d["y"][ix], sample_weight=weights(d, ix, 0.5, 0.0))
    return dict(model=clf, basis=x, family=family, allowed=allowed, mode=mode, n=int(len(ix)))


def raw_preds(bundle, d):
    k = bundle["basis"]
    clf = bundle["model"]
    family = bundle["family"]
    output = []
    for a in range(0, len(d["t"]), 2048):
        data = subset(d, slice(a, a + 2048))
        mat = representation(k.matrix(data), family)
        output.append(probs(clf, mat))
    p = np.concatenate(output)
    q = apply_links(p, d["links"])
    if family in ("counts", "ctx"):
        from formats import flags, resolve

        q = resolve(q, *flags(d), "counts")
    return p, q


def model_dir(mode, family):
    return ROOT / "transfer" / (mode + "_" + family)


def run(job):
    threadpool_limits(limits=1)
    mode, family, allowed, targets = job
    name = fitname(allowed)
    root = model_dir(mode, family)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (name + ".joblib")
    if path.exists():
        model = joblib.load(path)
    else:
        model = fit_svc(mode, family, allowed)
        tmp = path.with_suffix(".tmp")
        joblib.dump(model, tmp, compress=2)
        tmp.replace(path)
    assert tuple(model["allowed"]) == allowed
    for v in targets:
        assert v not in allowed
        file = root / v / (name + ".npz")
        if file.exists():
            continue
        d = load_video(mode, v)
        p, q = raw_preds(model, d)
        assert np.isfinite(q).all() and np.allclose(q.sum(1), 1, atol=1.0e-5)
        profile = compute_profiles(q, d)
        obj = dict(train=allowed, episode=v, x=profile, change=nov(profile))
        if len(allowed) == 7:
            obj.update(links=q.astype("f2"), unlinked=p.astype("f2"))
        save(file, **obj)
    return name, len(targets)


def profiles(mode, family, v, train):
    allowed = tuple(x for x in train if x != v)
    path = model_dir(mode, family) / v / (fitname(allowed) + ".npz")
    with np.load(path) as z:
        assert tuple(z["train"]) == allowed and v == str(z["episode"]) and v not in allowed
        return z["x"], z["change"]


def verify(mode, family):
    from block_score import summary
    from screen import map_targets

    g = gold()
    pred = np.full(len(g["src"]), -1, int)
    for test in VERS:
        train, val = split(test)
        for v in VERS:
            x, c = profiles(mode, family, v, train)
            assert x.shape == (len(av_labels(v)[1]), 4 * C) and np.isfinite(x).all()
        d = load_video(mode, test)
        with np.load(model_dir(mode, family) / test / (fitname(train) + ".npz")) as z:
            p = z["links"].astype("f4")
        for t in np.unique(g["t"][g["v"] == test]):
            ids = np.flatnonzero((g["v"] == test) & (g["t"] == t))
            sub = np.flatnonzero(d["t"] == t)
            for i, j in map_targets(g, ids, d["B"][sub]).items():
                pred[i] = p[sub[j]].argmax()
    s = summary(g, pred)
    print(mode, family, s["end"], s["correct"], flush=True)
    dump(model_dir(mode, family) / "audit.json", dict(fits=len(groups()), transfers=81, report=s))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("family")
    ap.add_argument("--jobs", type=int, default=7)
    a = ap.parse_args()
    q = [(a.mode, a.family, k, s) for k, s in groups().items()]
    assert len(q) == 63 and sum(len(s) for k, s in groups().items()) == 81
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for j, c in enumerate(pool.map(run, q)):
            if j % 10 == 0:
                print("crossfit", j + 1, c, flush=True)
    verify(a.mode, a.family)
