"""Rebuild the small stage 1 classifiers for an expanding history, no access to fitted upstream predictions."""

from base3 import *
from common import gold
import transfer, joblib
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from timebase import nov
from sklearn.svm import LinearSVC
from block_model import Basis, weights

PLAN = read(ROOT / "prospective_plan.json")
WORK = ROOT / "chrono"
MODE = "isolated"


def windows(test):
    i = VERS.index(test)
    assert i >= 4
    tr = VERS[: i - 1]
    val = VERS[i - 1]
    assert all(float(v) < float(val) < float(test) for v in tr)
    return tr, val


def groups0():
    plans = defaultdict(set)
    for te in PLAN["targets"]:
        tr, va = windows(te)
        for v in (*tr, va, te):
            plans[tuple(w for w in tr if w != v)].add(v)
    return plans


def fit(allowed):
    folder = UP / "features" / MODE
    g = gold()
    with np.load(folder / "aligned.npz") as z:
        ids = z["ix"]
        use = np.isin(g["v"][ids], allowed) & (g["src"][ids] != "bulk")
        d = {k: z[k][use] for k in ("local", "freq", "near", "env", "lex", "links")}
    d.update(
        words=np.array(read(folder / "aligned.json"))[use],
        img=np.zeros((int(use.sum()), 1), "f4"),
        src=g["src"][ids[use]],
        y=g["label"][ids[use]],
    )
    ix = np.arange(len(d["y"]))
    x = Basis(d, ix)
    x.scale.pop("img")
    X = transfer.representation(x.matrix(d), "counts")
    m = LinearSVC(C=0.65, random_state=SEED, max_iter=1500, dual="auto")
    m.fit(X, d["y"], sample_weight=weights(d, ix, 0.5, 0.0))
    return dict(model=m, basis=x, family="counts", allowed=allowed, mode=MODE, n=len(ix))


def rolepath(tr, v):
    return WORK / "roles" / fitname(tuple(u for u in tr if u != v)) / (v + ".npz")


def role(tr, v):
    with np.load(rolepath(tr, v)) as z:
        assert str(z["episode"]) == v and tuple(z["train"]) == tuple(u for u in tr if u != v)
        return z["x"], z["change"]


def generate(job):
    tr, tg = job
    path = WORK / "roles" / fitname(tr)
    path.mkdir(parents=True, exist_ok=True)
    assert not set(tr) & set(tg)
    with threadpool_limits(limits=1):
        model = fit(tr)
        joblib.dump(model, path / "classifier.joblib", compress=2)
        for v in sorted(tg):
            d = transfer.load_video(MODE, v)
            _, q = transfer.raw_preds(model, d)
            assert np.isfinite(q).all() and np.allclose(q.sum(1), 1, atol=1.0e-5)
            x = transfer.compute_profiles(q, d)
            save(path / (v + ".npz"), x=x, change=nov(x), links=q.astype("f2"), train=tr, episode=v)
    record = dict(train=tr, n=model["n"], classes=len(model["model"].classes_), targets=sorted(tg))
    print(fitname(tr), record["n"], record["targets"], flush=True)
    return record


if __name__ == "__main__":
    groups = groups0()
    with ProcessPoolExecutor(9) as pool:
        summary = list(pool.map(generate, groups.items()))
    for te in PLAN["targets"]:
        tr, va = windows(te)
        for v in (*tr, va, te):
            assert role(tr, v)[0].shape == (dur(v), 68)
    dump(
        WORK / "roles/index.json",
        dict(plan=sha(ROOT / "prospective_plan.json"), models=summary),
        True,
    )
