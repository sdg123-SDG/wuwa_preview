"""Apply saved models to any chapter layout in an outer test episode. No test references."""

from combine3 import *
from nets3 import Net, predict, opts, torch
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import argparse


def resolve(name):
    return tuple(name.split("/", 1)) if "/" in name else ("first", name)


def predict_one(d, name, memo, owner=None):
    if name in memo:
        return memo[name]
    assert len(d.vs) == 1 and d.truth is None
    v = owner or d.vs[0]
    fam, model = resolve(name)
    tr, val = split(v)
    assert d.vs[0] == (val if owner is not None else v)
    spec = read(dest(fam, model, v).with_suffix(".json"))
    if "members" in spec:
        kind = spec.get("kind", "z")
        s = np.average(
            [pergroup(d.q, predict_one(d, m, memo, owner), kind) for m in spec["members"]],
            axis=0,
            weights=spec.get("weights"),
        )
        s = s.astype("f4")
    else:
        assert tuple(spec["train"]) == tr and spec["validation"] == val and spec["test"] == v
        dr = ROOT / "models" / fam / model / v
        x, names = d.matrix(spec["view"])
        if (dr / "tree.txt").exists():
            clf = lgb.Booster(model_file=str(dr / "tree.txt"))
            assert tuple(clf.feature_name()) == names
            s = clf.predict(x, raw_score=True, num_threads=1).astype("f4")
        elif (dr / "linear.npz").exists():
            with np.load(dr / "linear.npz") as z:
                assert tuple(z["names"]) == names
                x = ((x - z["mu"]) / z["sd"]).clip(-4, 4)
                s = (x @ z["coef"][0] + z["offset"]).astype("f4")
        elif "model_params" in spec and "arch" in spec["model_params"]:
            with np.load(dr / "normalization.npz") as z:
                assert tuple(z["names"]) == names
                x = ((x - z["mu"]) / z["sd"]).clip(-4, 4)
            inputs = (
                torch.from_numpy(d.pad(x, 0.0)),
                torch.from_numpy(np.arange(36)[None, :] < d.lengths[:, None]),
            )
            net = Net(**spec["model_params"])
            ss = []
            for seed in spec["seeds"]:
                net.load_state_dict(
                    torch.load(dr / (str(seed) + ".pt"), weights_only=True, map_location="cpu")
                )
                ss.append(predict(net, inputs))
            s = np.mean(ss, 0).astype("f4")
        elif spec.get("backend") == "kernel":
            from kernels3 import infer_kernel

            s = infer_kernel(d, x, dr, spec)
        elif spec.get("backend") == "forest":
            from forest3 import infer_forest

            s = infer_forest(d, x, dr, spec)
        else:
            raise ValueError((name, spec.keys()))
    assert len(s) == len(d.t) and np.isfinite(s).all(), name
    memo[name] = s
    return s


def apply(v, mode, models):
    d = data([v], split(v)[0], mode)
    memo = {}
    for key in models:
        predict_one(d, key, memo)
    return d, memo


def cachepath(mode, model, v):
    return ROOT / "pred" / mode / model / (v + ".npz")


def worker_run(job):
    v, modes, models = job
    opts("cpu")
    errs = {}
    with threadpool_limits(limits=1):
        for mode in modes:
            d, memo = apply(v, mode, models)
            for model, s in memo.items():
                if mode in ("ref", "auto"):
                    old = loadscore(v, model, "test" if mode == "ref" else "auto")
                    err = float(np.max(np.abs(s - old)))
                    errs[f"{mode}/{model}"] = err
                    assert err < 3e-5, (v, mode, model, err)
                    assert order(d.q, old) == order(d.q, s), (v, mode, model, err, "order mismatch")
                save(cachepath(mode, model, v), v=v, mode=mode, t=d.t, y=s)
    return v, errs


def predict_many(models, modes, tag, jobs=9):
    with ProcessPoolExecutor(jobs) as pool:
        test = dict(pool.map(worker_run, [(v, modes, models) for v in VERS]))
    dump(
        ROOT / "verification" / (tag + ".json"),
        dict(models=models, modes=modes, max_abs_delta=test),
        True,
    )
    print("verified", len(test), max([a for b in test.values() for a in b.values()] or [0]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=["fixed"])
    p.add_argument(
        "--modes",
        nargs="+",
        default=["ref", "auto", "phase10", "phase5", "steady", "shift-3", "shift3"],
    )
    p.add_argument("--tag", default="initial_inference")
    p.add_argument("--jobs", type=int, default=9)
    o = p.parse_args()
    predict_many(o.models, o.modes, o.tag, o.jobs)
