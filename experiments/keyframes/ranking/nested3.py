"""Additional grouped inner CV matching the frozen reference model family and hyperparameter grid.
Only unsupervised inputs from each individual episode, no upstream fitted labels, no stored old predictions or embeddings.
"""

from combine3 import *
from exp.splits import inner_folds
from exp.models import LambdaRankRanker
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import warnings, time

warnings.filterwarnings("ignore", message="X does not have valid feature names")
ORIG = read(PROJECT / "src/exp/configs/task3.json")
assert ORIG["seed"] == 20261119 and ORIG["inner"]["k"] == 4


def pure(v, view):
    assert view in ("time", "vision", "text", "baseplus", "lean", "care")
    z = {}
    for part in ("features", "extra"):
        with np.load(ROOT / f"{part}/ref/{v}.npz") as f:
            z.update({k: a for k, a in f.items() if k != "t"})
    if view == "care":
        from jitter3 import KEYS

        return np.column_stack([z[k][:, j] for k, j in KEYS.items()])
    return select(z, view)[0]


def Xteach(v, arr):
    m = rows_to_array(refs(v), "status") == "B"
    return arr[m], flat(test_labs(v, True), "g"), [len(r["t"]) for r in test_labs(v, True)]


def nested(v, view, cache):
    seed = ORIG["seed"]
    dev = [u for u in VERS if u != v]
    # Cache supplies features only. Training and inner selection exclusively on B chapters.
    material = {u: Xteach(u, cache[u]) for u in dev}
    meta = ORIG["model_grids"]["lambdarank"]
    k = ORIG["inner"]["k"]
    splits = inner_folds(dev, k, seed)

    def dataset(train):
        tr = [material[u] for u in VERS if u in train]
        x = np.vstack([a[0] for a in tr])
        y = np.concatenate([a[1] for a in tr])
        sizes = sum((a[2] for a in tr), [])
        sc = StandardScaler().fit(x)
        return sc.transform(x).astype("f4"), y, sizes, sc

    def model(x, y, sizes, leaves, nt):
        p = dict(num_leaves=leaves, n_estimators=nt, learning_rate=meta["learning_rate"][0])
        return LambdaRankRanker(p, seed, 2).fit(x, y, sizes)

    results = defaultdict(dict)
    nt = max(meta["n_estimators"])
    for tr, va in splits:
        assert not set(tr) & (set(va) | {v}) and not set(va) & {v}
        x, y, sizes, sc = dataset(tr)
        for leaf in meta["num_leaves"]:
            m = model(x, y, sizes, leaf, nt)
            for ep in va:
                xx = sc.transform(cache[ep]).astype("f4")
                for it in meta["n_estimators"]:
                    s = m.m.booster_.predict(xx, num_iteration=it, num_threads=1)
                    results[(leaf, it)][ep] = evaluate(ep, order(layout(ep), s), True)["n3"]
    best = max(results, key=lambda p: np.mean(list(results[p].values())))
    assert all(set(a) == set(dev) for a in results.values())
    x, y, sizes, sc = dataset(dev)
    m = model(x, y, sizes, *best)
    test = sc.transform(cache[v]).astype("f4")
    s = m.m.booster_.predict(test, num_threads=1).astype("f4")
    path = ROOT / "models/nested" / view / v
    path.mkdir(parents=True, exist_ok=True)
    m.m.booster_.save_model(str(path / "ranker.txt"))
    save(path / "pred.npz", s=s, t=flat(layout(v)), train=dev, test=v, mu=sc.mean_, scale=sc.scale_)
    dump(
        path / "selection.json",
        dict(
            test=v,
            dev=dev,
            seed=seed,
            grid={str(k): r for k, r in results.items()},
            splits=splits,
            best=best,
            train_groups=len(sizes),
            dim=x.shape[1],
        ),
        True,
    )


def work(job):
    v, views = job
    start = time.monotonic()
    with threadpool_limits(limits=1):
        for view in views:
            cache = {a: pure(a, view) for a in VERS}
            nested(v, view, cache)
            print(v, view, round(time.monotonic() - start, 2), flush=True)
    return v


def assess_nested(views):
    agg = []
    rows = []
    hist = [evaluate(v, historder(v))["n3"] for v in VERS]
    for view in views:
        vals = []
        for v in VERS:
            path = ROOT / "models/nested" / view / v
            with np.load(path / "pred.npz") as d:
                assert v not in d["train"] and str(d["test"]) == v
                score = d["s"]
            ids = order(layout(v), score)
            out = evaluate(v, ids)
            out["clean"] = evaluate(v, ids, True)["n3"]
            vals.append(out)
            rows.append(dict(model=view, v=v, **out))
        label = summary(vals)
        b = paired(np.array([w["n3"] for w in vals]) - hist)
        stat = dict(
            model=view, **label, delta=b["mean"], wins=b["higher"], low=b["ci"][0], high=b["ci"][1]
        )
        print(view, *[round(stat[k], 4) for k in ("n3", "p1", "p3", "r3", "delta", "wins")])
        agg.append(stat)
    dr = ROOT / "tables/nested"
    write_csv(dr / "overall.csv", agg)
    write_csv(dr / "per_episode.csv", rows)
    dump(dr / "report.json", agg, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("views", nargs="*", default=["time", "vision", "text", "care", "baseplus"])
    p.add_argument("--eval", action="store_true")
    o = p.parse_args()
    if not o.eval:
        with ProcessPoolExecutor(9) as pool:
            print(list(pool.map(work, [(v, o.views) for v in VERS])))
    assess_nested(o.views)
