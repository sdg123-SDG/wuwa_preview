"""Rolling-origin ranking in the order of release. Only untrained per-episode measurements and recorded chapter intervals."""

from nets3 import *
from nested3 import pure
from forest3 import SEEDS
from combine3 import pergroup
from metrics3 import order, evaluate, summary
from threadpoolctl import threadpool_limits
import lightgbm as lgb

PLAN = read(ROOT / "forward_plan.json")
DR = ROOT / "forward"


def raw(vs, view, fit):
    z = []
    q = []
    lab = []
    for v in vs:
        x = pure(v, view)
        rows = layout(v)
        assert len(x) == len(flat(rows))
        if fit:
            keep = [r["status"] == "B" for r in refs(v)]
            x = x[np.repeat(keep, [len(r["t"]) for r in rows])]
            rows = [r for flag, r in zip(keep, rows) if flag]
            lab += test_labs(v, True)
        q += rows
        z.append(x)
    result = Group(tuple(vs), q, dict(measure=np.vstack(z)), lab if fit else None)
    if fit:
        assert np.array_equal(result.t, flat(lab))
    return result


def run(v):
    i = VERS.index(v)
    tr = VERS[: i - 1]
    val = VERS[i - 1]
    st = time.monotonic()
    assert len(tr) >= 3 and all(float(u) < float(val) < float(v) for u in tr)
    p = DR / v
    p.mkdir(parents=True, exist_ok=True)
    scores = {}
    choices = {}
    opts("cpu")
    with threadpool_limits(limits=1):
        for view in ("time", "vision", "text", "care"):
            g = dict(
                fit=raw(tr, view, True), val=raw([val], view, True), test=raw([v], view, False)
            )
            assert g["test"].truth == None
            xx = {name: d.parts["measure"].astype("f4") for name, d in g.items()}
            steps = [24, 48, 80, 120, 180, 260, 360]
            individual = []
            selections = []
            ds = lgb.Dataset(xx["fit"], label=(g["fit"].y > 0).astype(int))
            for seed in SEEDS:
                opts0 = dict(
                    objective="binary",
                    learning_rate=0.045,
                    num_leaves=9,
                    min_data_in_leaf=52,
                    max_depth=5,
                    verbosity=-1,
                    lambda_l2=2.0,
                    feature_fraction=0.47,
                    bagging_fraction=1.0,
                    seed=seed,
                    deterministic=True,
                    num_threads=1,
                    force_col_wise=True,
                    max_bin=63,
                )
                model = lgb.train(opts0, ds, num_boost_round=max(steps))
                m = [
                    quality(
                        model.predict(xx["val"], num_iteration=e, raw_score=True, num_threads=1),
                        g["val"],
                    )
                    for e in steps
                ]
                best = steps[int(np.argmax(m))]
                selections.append(best)
                model.save_model(str(p / f"{view}_{seed}.txt"), num_iteration=best)
                individual.append(
                    model.predict(xx["test"], num_iteration=best, raw_score=True, num_threads=1)
                )
            choices[view] = dict(
                nlabels=len(g["fit"].t), dim=xx["fit"].shape[1], iterations=selections
            )
            scores[view] = np.mean(individual, 0)
        cfg = dict(p=xx["fit"].shape[1], arch="set", dim=64, drop=0.3)
        assert cfg["p"] == 329
        xx, mu, sd = prep(xx["fit"], xx)
        save(p / "normalization.npz", mu=mu, sd=sd)
        ds, target = loaders(g, xx, "mix", "cpu")
        steps = read(ROOT / "first_plan.json")["neural"]["steps"]
        candidates = [
            fitseed(g["val"], "cpu", cfg, ds, target, "mix", steps, seed, 48, 0.0025)
            for seed in SEEDS[:3]
        ]
        perf = [quality(np.mean([pr[0][t] for pr in candidates], 0), g["val"]) for t in steps]
        t = steps[int(np.argmax(perf))]
        choices["set"] = dict(config=cfg, epoch=t)
        pts = []
        net = Net(**cfg)
        for seed, (_, params, trace) in zip(SEEDS[:3], candidates):
            net.load_state_dict(params[t])
            torch.save(params[t], p / f"set_{seed}.pt")
            pts.append(predict(net, ds["test"]))
        scores["set"] = np.mean(pts, 0)
        scores["combined"] = np.mean(
            [pergroup(g["test"].q, scores[key]) for key in ("care", "set")], 0
        )
        save(p / "pred.npz", t=g["test"].t, train=tr, valid=val, held=v, **scores)
        dump(
            p / "config.json",
            dict(
                train=tr,
                valid=val,
                test=v,
                plan=sha(ROOT / "forward_plan.json"),
                parameters=choices,
            ),
            True,
        )
    print(v, tr, val, round(time.monotonic() - st, 2), flush=True)


def analyze():
    stats = []
    summary0 = []
    delta = {}
    for v in PLAN["targets"]:
        with np.load(DR / v / "pred.npz") as f:
            assert all(
                float(z) < float(f["valid"]) < float(v) for z in f["train"]
            ) and np.array_equal(flat(layout(v)), f["t"])
            for name in ("time", "vision", "text", "care", "set", "combined"):
                selections = order(layout(v), f[name])
                box = evaluate(v, selections)
                stats.append(
                    dict(
                        test=v,
                        valid=str(f["valid"]),
                        train=len(f["train"]),
                        method=name,
                        clean=evaluate(v, selections, True)["n3"],
                        **box,
                    )
                )
    for name in dict.fromkeys(q["method"] for q in stats):
        obs = [
            {k: v for k, v in r.items() if k not in ("test", "valid", "train", "method")}
            for r in stats
            if r["method"] == name
        ]
        val = summary(obs)
        summary0.append(dict(method=name, **val))
        base = lambda key: np.array([r["n3"] for r in stats if r["method"] == key])
        delta[name] = paired(base(name) - base("vision"))
        print(name, base(name).round(3).tolist(), round(val["n3"], 4))
    path = ROOT / "tables/forward"
    write_csv(path / "per_episode.csv", stats)
    dump(path / "report.json", dict(results=summary0, delta=delta), True)


if __name__ == "__main__":
    if "--eval" not in sys.argv:
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(run, PLAN["targets"]))
    analyze()
