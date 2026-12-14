"""Use the most recent development episode for final training after fixing training lengths."""

from forward3 import *
import torch.nn as nn
from nets3 import weights_for, rankloss
import torch.nn.functional as F

RE = ROOT / "forward_refit"


def repredict(group, X, netspec, seed, step, out):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(**netspec)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, max(read(ROOT / "first_plan.json")["neural"]["steps"]), 0.0025 * 0.06
    )
    ds, target = loaders(group, X, "mix", "cpu")
    x, m = ds["fit"]
    a, b = target
    net.train()
    for e in range(step):
        perm = rng.permutation(len(x))
        for j in range(0, len(x), 48):
            ix = torch.as_tensor(perm[j : j + 48])
            opt.zero_grad(set_to_none=True)
            y = net(x[ix], m[ix])
            loss = rankloss(y, a[ix], b[ix], "mix")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
    torch.save(net.state_dict(), out / f"set_{seed}.pt")
    net.eval()
    return predict(net, ds["test"])


def job(v):
    opts("cpu")
    a = read(DR / v / "config.json")
    tr = tuple(a["train"] + [a["valid"]])
    assert tr == VERS[: VERS.index(v)]
    assert max(map(float, tr)) < float(v) and a["plan"] == sha(ROOT / "forward_plan.json")
    p = RE / v
    p.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    z = {}
    with threadpool_limits(limits=1):
        for view in ["vision", "text", "care"]:
            g = dict(fit=raw(tr, view, True), test=raw([v], view, False))
            xx = {k: r.parts["measure"].astype("f4") for k, r in g.items()}
            ds = lgb.Dataset(xx["fit"], label=(g["fit"].y > 0).astype(int))
            pr = []
            for seed, count in zip(SEEDS, a["parameters"][view]["iterations"], strict=True):
                config = dict(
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
                model = lgb.train(config, ds, num_boost_round=count)
                model.save_model(str(p / f"{view}_{seed}.txt"))
                pr.append(model.predict(xx["test"], raw_score=True, num_threads=1))
            z[view] = np.mean(pr, 0)
        norm, mu, sd = prep(xx["fit"], xx)
        save(p / "normalization.npz", mu=mu, sd=sd)
        par = a["parameters"]["set"]
        z["set"] = np.mean(
            [repredict(g, norm, par["config"], seed, par["epoch"], p) for seed in SEEDS[:3]], 0
        )
        z["combined"] = np.mean([pergroup(g["test"].q, z[m]) for m in ("care", "set")], 0)
        save(p / "pred.npz", train=tr, t=g["test"].t, test=v, **z)
        dump(
            p / "trained.json",
            dict(
                train=tr,
                test=v,
                based_on=sha(DR / v / "config.json"),
                plan=sha(ROOT / "forward_refit_plan.json"),
            ),
            True,
        )
    print(v, len(tr), round(time.monotonic() - start, 1), flush=True)


def report():
    table = []
    overall = []
    est = {}
    for key in read(ROOT / "forward_refit_plan.json")["methods"]:
        delta = []
        metrics = []
        for v in PLAN["targets"]:
            with np.load(RE / v / "pred.npz") as f:
                assert (
                    np.array_equal(f["t"], flat(layout(v)))
                    and tuple(f["train"]) == VERS[: VERS.index(v)]
                )
                r = evaluate(v, order(layout(v), f[key]))
                tr = len(f["train"])
            with np.load(DR / v / "pred.npz") as f:
                base = evaluate(v, order(layout(v), f[key]))
            table.append(dict(method=key, v=v, train=tr, prior=base["n3"], **r))
            delta.append(r["n3"] - base["n3"])
            metrics.append(r)
        q = summary(metrics)
        overall.append(dict(method=key, **q))
        est[key] = paired(delta)
        print(key, round(q["n3"], 4), round(est[key]["mean"], 4), est[key]["higher"])
    path = ROOT / "tables/forward"
    write_csv(path / "refit.csv", table)
    dump(path / "refit.json", dict(results=overall, delta=est), True)


if __name__ == "__main__":
    if "--eval" not in sys.argv:
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(job, PLAN["targets"]))
    report()
