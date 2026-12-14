"""Censored relevance experiments. Distinguish a chosen and an unexposed second.
In training, conditional ranking uses observed reference candidate lists only. Missing items
receive no relevance labels in that branch, but can inform the sampling probability model.
"""

from exposure3 import E, values
from jitter3 import matrix, valfunc, P
from base3 import *
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
import time, argparse

METHODS = ("availability", "conditional", "joint", "prior", "plain")
ITERS = (40, 80, 140, 220, 320)


def arrays(v, view):
    q, x, names = matrix(v, "many_" + view, False)
    a = values(v, view, q)
    return (
        q,
        np.column_stack([a, x]),
        tuple([f"sampler_{i}" for i in range(a.shape[1])] + list(names)),
    )


def getfit(v, view):
    q, x, names = arrays(v, view)
    gold = refs(v)
    used = []
    seen = []
    selected = []
    lengths = []
    for r, k in slices(q):
        g = gold[r["j"]]
        if g["status"] != "B":
            continue
        y = dict(zip(g["t"], g["g"]))
        used.append(x[k])
        seen += [int(t in y) for t in r["t"]]
        selected += [int(y.get(t, 0) > 0) for t in r["t"]]
        lengths.append(len(r["t"]))
    seen = np.array(seen)
    selected = np.array(selected)
    assert np.all(selected <= seen)
    return np.vstack(used), seen, selected, names, np.array(lengths)


def get_arrays(vv):
    batches = [getfit(v, view) for v in vv for view in P["train"]]
    assert len(set(x[3] for x in batches)) == 1
    return (
        np.vstack([x[0] for x in batches]),
        np.concatenate([x[1] for x in batches]),
        np.concatenate([x[2] for x in batches]),
        batches[0][3],
    )


def fit_one(job):
    test, tag, include = job
    tr, val = split(test)
    st = time.monotonic()
    seeds = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[tag][:3]
    with threadpool_limits(limits=1):
        path = ROOT / "models/propensity" / tag / test
        path.mkdir(exist_ok=True, parents=True)
        X, a, y, names = get_arrays(tr)
        qv, V, nv = arrays(val, "dev_auto")
        qt, T, nt = arrays(test, "auto")
        assert names == nv == nt
        val_score = valfunc(val, qv)
        joint = {}
        fits = []
        for method in include:
            ix = [
                j
                for j, n in enumerate(names)
                if (method == "prior" and n.startswith("sampler_"))
                or (method in ("conditional", "plain") and not n.startswith("sampler_"))
                or method in ("availability", "joint")
            ]
            target = a if method == "availability" else y
            mask = (a == 1) if method == "conditional" else (np.ones(len(X), bool))
            subset = X[mask][:, ix].copy()
            feature = [names[j] for j in ix]
            ds = lgb.Dataset(subset, label=target[mask], feature_name=feature)
            stats = dict(
                method=method,
                samples=len(subset),
                positive=int(target[mask].sum()),
                dim=len(ix),
                fits=[],
            )
            vals = []
            tests = []
            for seed in seeds:
                params = dict(
                    objective="binary",
                    seed=seed,
                    learning_rate=0.047,
                    num_leaves=12,
                    min_data_in_leaf=100,
                    max_depth=5,
                    verbosity=-1,
                    lambda_l2=3.0,
                    feature_fraction=0.54,
                    bagging_fraction=0.85,
                    bagging_freq=1,
                    num_threads=1,
                    deterministic=True,
                    force_col_wise=True,
                    max_bin=63,
                )
                m = lgb.train(params, ds, num_boost_round=ITERS[-1])
                steps = ITERS if method != "availability" else (140,)
                v_scores = [
                    m.predict(V[:, ix], num_iteration=e, raw_score=True, num_threads=1)
                    for e in steps
                ]
                perf = [val_score(z) for z in v_scores] if method != "availability" else [None]
                j = int(np.argmax(perf)) if len(perf) > 1 else 0
                epoch = steps[j]
                m.save_model(str(path / f"{method}_{seed}.txt"), num_iteration=epoch)
                vals.append(v_scores[j])
                tests.append(
                    m.predict(T[:, ix], num_iteration=epoch, raw_score=True, num_threads=1)
                )
                stats["fits"].append(dict(seed=seed, epoch=epoch, n3=perf))
            fits.append(stats)
            for key, raw in (("dev", vals), ("auto", tests)):
                joint[key + "_" + method] = np.stack(raw).astype("f4")
        save(path / "scores.npz", dev_t=flat(qv), auto_t=flat(qt), **joint)
        dump(
            path / "meta.json",
            dict(
                test=test,
                valid=val,
                train=tr,
                groups=len(tr) * len(P["train"]),
                seeds=seeds,
                tag=tag,
                spec=sha(ROOT / "exposure_plan.json"),
                fits=fits,
            ),
            True,
        )
        print(
            test,
            tag,
            len(X),
            int(a.sum()),
            int(y.sum()),
            round(time.monotonic() - st, 1),
            flush=True,
        )
    return test


def derived(v, tag, dev=False):
    tr, val = split(v)
    u = val if dev else v
    key = "dev" if dev else "auto"
    mode = "dev_auto" if dev else "auto"
    root = ROOT / f"models/propensity/{tag}/{v}"
    q = layout(u, "many_" + mode)
    meta = read(root / "meta.json")
    assert (meta["test"], meta["valid"], tuple(meta["train"])) == (v, val, tr)
    assert meta["spec"] == sha(ROOT / "exposure_plan.json")
    with np.load(root / "scores.npz") as z:
        assert np.array_equal(z[key + "_t"], flat(q))
        d = {m: z[f"{key}_{m}"].mean(0, dtype="f8") for m in METHODS if f"{key}_{m}" in z}
    if "availability" in d and "conditional" in d:
        d["censored"] = np.log(expit(d["conditional"]) * expit(d["availability"]) + 1.0e-8)
        d["heuristic_conditional"] = np.log(
            expit(d["conditional"]) * (0.05 + values(u, mode, q)[:, 2]) + 1.0e-8
        )
    return q, d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="*", default=["original"])
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--methods", nargs="+", default=METHODS)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(fit_one, [(v, tag, a.methods) for tag in a.tags for v in VERS]))
