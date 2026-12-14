"""Project the SAME retrained algorithms to frozen reference candidates and automatic candidates.
Scores of the models that saw perturbed groups are independent of test annotations.
"""

from jitter_net3 import *
from inference3 import apply, predict_one, threadpool_limits
from metrics3 import historder
from diversity3 import decode
import time

NMODELS = ("plain_pgl_top", "plain_bilstm_mix", "plain_deep_mix")


def predict_shift(test, v, mode, trees=True, models=NMODELS, run_type="plain"):
    # Prediction uses the trained, label-independent features, no schedule flags.
    q, X, names = matrix(v, mode, run_type == "support")
    vals = {}
    if trees:
        url = ROOT / "models/jitter" / run_type / test
        cfg = read(url / "fit.json")
        assert tuple(cfg["train"]) == split(test)[0] and v not in cfg["train"]
        pred = []
        for item in cfg["grid"]:
            m = lgb.Booster(
                model_file=str(url / (item["model"] + "_" + str(item["seed"]) + ".txt"))
            )
            assert tuple(m.feature_name()) == names
            pred.append(m.predict(X, raw_score=True, num_threads=1).astype("f4").astype("f8"))
        vals["jitter"] = np.mean([pergroup(q, a) for a in pred], axis=0)
    for name in models:
        url = ROOT / f"models/shift_net/{name}/{test}"
        spec = read(url / "spec.json")
        assert tuple(spec["train"]) == split(test)[0] and v not in spec["train"]
        with np.load(url / "scores.npz") as z:
            assert tuple(z["names"]) == names
            tx = np.clip((X - z["mu"]) / z["sd"], -4, 4)
        d = tensors([len(r["t"]) for r in q], tx)
        net = Net(**spec["config"])
        pred = []
        for seed in spec["seeds"]:
            net.load_state_dict(
                torch.load(url / (str(seed) + ".pt"), weights_only=True, map_location="cpu")
            )
            pred.append(neural_pred(net, d))
        vals[name] = np.mean(pred, 0).astype("f8")
    return q, vals


def add(z, q, bag, old):
    loc = lambda a: pergroup(q, a)
    j = loc(z["jitter"])
    n = loc(z[NMODELS[0]])
    l = loc(z[NMODELS[1]])
    s = loc(z[NMODELS[2]])
    a = loc(old)
    b = loc(bag)
    robust = loc(0.5 * j + 0.5 * a)
    return dict(
        original=a,
        shift=j,
        pgl=n,
        robust=robust,
        dual=0.75 * robust + 0.25 * n,
        lstm=0.75 * robust + 0.25 * l,
        deep=0.75 * robust + 0.25 * s,
        stack=0.5 * robust + 0.5 * loc((n + l + s) / 3.0),
        compact=0.5 * b + 0.25 * j + 0.25 * n,
        trees=0.5 * b + 0.5 * j,
        standalone=0.5 * j + 0.5 * n,
    )


def obtain(test, ref, dev):
    v = split(test)[1] if dev else test
    prefix = "dev_" if dev else ""
    if ref:
        q, z = predict_shift(test, v, "ref")
        if dev:
            d = data([v], split(test)[0], "ref")
            buffer = {}
            pred = predict_one(d, "second/pair", buffer, owner=test)
            old = pred
            bag = buffer["bag/binary_gist"]
        else:
            old = loadscore(v, "second/pair")
            bag = loadscore(v, "bag/binary_gist")
    else:
        q, z = predict_shift(test, v, "many_" + prefix + "auto")
        q0, old, _, _ = extraction(v, "second/pair", "extended", "medium", dev)
        q1, bag, _, _ = extraction(v, "bag/binary_gist", "extended", "medium", dev)
        assert np.array_equal(flat(q), flat(q0)) and np.array_equal(flat(q), flat(q1))
        qr, check = score_jitter(test, "plain", dev)
        assert np.allclose(z["jitter"], check, atol=1.0e-6)
        for name in NMODELS:
            assert np.max(abs(pergroup(q, z[name]) - nnscore(test, name, dev))) < 1.0e-5
    return q, add(z, q, bag, old)


def choices(v, q, s, ref):
    ids = decode(v, q, s, ("mmr", 0.5)) if ref else robust_orders(v, q, s, 0.5, 3)
    return ids, top(q, ids)


def result(v, q, z, ref, dev):
    ids, sel = choices(v, q, z, ref)
    return evaluate(v, ids, clean=dev) if ref else evaluate_auto(v, q, sel, clean=dev)


def recheck(test):
    with threadpool_limits(limits=1):
        opts("cpu")
        start = time.monotonic()
        out = []
        for ref in (True, False):
            branch = "ref" if ref else "auto"
            val = split(test)[1]
            q, z = obtain(test, ref, True)
            vstats = {k: result(val, q, s, ref, True) for k, s in z.items()}
            maxv = max(x["n3"] for x in vstats.values())
            best = max(
                (k for k, s in vstats.items() if s["n3"] >= maxv - 0.005),
                key=lambda k: (vstats[k]["distinct"], vstats[k]["n3"]),
            )
            path = ROOT / "scores" / "paired_eval" / branch / test
            dump(
                path / "validation.json",
                dict(episode=val, train=split(test)[0], test=test, grid=vstats, winner=best),
                True,
            )
            g, tests = obtain(test, ref, False)
            save(path / "test.npz", t=flat(g), **tests)
            tests["valchoice"] = tests[best]
            vstats["valchoice"] = vstats[best]
            for k, s in tests.items():
                a = result(test, g, s, ref, False)
                out.append(
                    dict(
                        v=test,
                        mode=branch,
                        model=k,
                        choice=best if k == "valchoice" else k,
                        valid=val,
                        validscore=vstats[k]["n3"],
                        **a,
                    )
                )
        print(test, round(time.monotonic() - start, 1), flush=True)
        return out


def report_final(rows):
    for branch in ("ref", "auto"):
        take = [x for x in rows if x["mode"] == branch]
        models = list(dict.fromkeys(x["model"] for x in take))
        summ = []
        print(branch)
        for name in models:
            data = [
                {
                    k: v
                    for k, v in x.items()
                    if k not in ("v", "mode", "model", "choice", "valid", "validscore")
                }
                for x in take
                if x["model"] == name
            ]
            r = summary(data) if branch == "ref" else aggregate(data)
            print(
                name,
                round(r["n3"], 4),
                round(r["p1"], 4),
                round(r["hit"], 3),
                round(r["distinct"], 2),
                r.get("recovered", ""),
                r.get("similar", ""),
            )
            summ.append(dict(model=name, **r))
        d = ROOT / "tables" / "convergence" / branch
        write_csv(d / "per_episode.csv", take)
        write_csv(d / "overall.csv", summ)
        dump(d / "summary.json", summ, True)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(recheck, VERS))
    report_final(sum(rows, []))
