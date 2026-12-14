"""First-pass cross-fitting for six-candidate refitting. No E1 or E2 trained channels in any fitted proxy."""

from base3 import *
from jitter3 import P, augmented_train, matrix
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import lightgbm as lgb, time, argparse

PLAN = read(ROOT / "stack_plan.json")
GROUP = os.environ.get("KEYFRAME_CALIB", "original")
assert GROUP in read(ROOT / "allocator_repeat.json")["groups"]
CAL_SEEDS = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[GROUP][:2]
assert GROUP != "original" or CAL_SEEDS == PLAN["base"]["seed"]
STACK = ROOT / "rerank" if GROUP == "original" else ROOT / "rerank_repeats" / GROUP


def tasks():
    jobs = defaultdict(set)
    ledger = []
    for test in VERS:
        tr, val = split(test)
        for held in tr:
            inner = tuple(z for z in tr if z != held)
            assert len(inner) == 6 and set(inner).isdisjoint({test, val, held})
            for scope in P["train"]:
                jobs[inner].add((held, scope))
            ledger.append(dict(test=test, val=val, scored=held, fold=fitname(inner), fit=inner))
        jobs[tr].add((val, "dev_auto"))
        jobs[tr].add((test, "auto"))
        for v in (val, test):
            ledger.append(dict(test=test, val=val, scored=v, fold=fitname(tr), fit=tr))
    return [(tr, sorted(s)) for tr, s in jobs.items()], ledger


def basepath(tr):
    return STACK / "first" / fitname(tr)


def load(tr, v, view):
    assert v not in tr
    path = basepath(tr)
    info = read(path / "meta.json")
    assert tuple(info["train"]) == tr and info["control"] == sha(ROOT / "stack_plan.json")
    with np.load(path / f"{v}_{view}.npz") as z:
        assert (
            v == str(z["held"])
            and tuple(z["train"]) == tr
            and np.array_equal(z["t"], flat(layout(v, "many_" + view)))
        )
        return z["scores"].astype("f8")


def run(job):
    tr, opts = job
    path = basepath(tr)
    path.mkdir(parents=True, exist_ok=True)
    st = time.monotonic()
    assert set(tr).isdisjoint(set(v for v, m in opts))
    if (path / "meta.json").is_file():
        assert read(path / "meta.json")["control"] == sha(ROOT / "stack_plan.json")
        for v, m in opts:
            load(tr, v, m)
        return
    with threadpool_limits(limits=1):
        x, y, g, names, detail = augmented_train(tr, "plain")
        assert x.shape[1] == 329 and set(m[0] for m in detail) == set(tr)
        query = {}
        for v, view in opts:
            q, a, cols = matrix(v, "many_" + view, False)
            assert names == cols
            query[v, view] = (flat(q), a)
        preds = defaultdict(list)
        base = PLAN["base"]
        hashes = {}
        for method in base["objectives"]:
            binary = method == "binary"
            lab = (y > 0).astype(int) if binary else y
            ds = lgb.Dataset(x, label=lab, group=None if binary else g, feature_name=list(names))
            for seed in CAL_SEEDS:
                params = dict(
                    objective=method,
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
                    seed=seed,
                )
                if not binary:
                    params.update(label_gain=[0, 1, 3], lambdarank_truncation_level=6)
                m = lgb.train(params, ds, num_boost_round=base["rounds"])
                p = path / f"{method}_{seed}.txt"
                m.save_model(str(p))
                hashes[p.name] = sha(p)
                for key, (_, a) in query.items():
                    preds[key].append(m.predict(a, raw_score=True, num_threads=1).astype("f4"))
        for v, view in opts:
            save(
                path / f"{v}_{view}.npz",
                t=query[v, view][0],
                train=tr,
                held=v,
                scores=np.stack(preds[v, view]),
            )
        dump(
            path / "meta.json",
            dict(
                train=tr,
                outputs=opts,
                seeds=CAL_SEEDS,
                features=x.shape[1],
                rows=len(y),
                groups=len(g),
                positive=int((y > 0).sum()),
                control=sha(ROOT / "stack_plan.json"),
                hashes=hashes,
                elapsed=time.monotonic() - st,
            ),
            True,
        )
        print(fitname(tr), len(opts), round(time.monotonic() - st, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=16)
    a = p.parse_args()
    items, ledger = tasks()
    print(len(items), "fits for", len(ledger), "roles", flush=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        list(pool.map(run, items))
    dump(STACK / "ledger.json", dict(plan=sha(ROOT / "stack_plan.json"), rows=ledger), True)
