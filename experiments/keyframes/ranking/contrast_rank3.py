"""Frozen encoders for chapter context. One separately trained encoder per outer split."""

from base3 import *
from nets3 import fold, fitnet, opts, quality, output, prep, dest, modelpath
from trees3 import tree
from forest3 import SEEDS
from features3 import check, stack, represent, normalize, matrix_stats, catparts
from kernels3 import center_rows
from combine3 import loadscore, pergroup
from deployed3 import order, evaluate, summary, evaluate_auto, aggregate, top
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from scipy.linalg import solve
import itertools, time
from argparse import ArgumentParser

P0 = read(ROOT / "contrast_plan.json")
OUT = ROOT / "tables/contrast"


def relatives(x):
    # Entire offline episode is available. No target or other episode needed for these ranks.
    n = len(x)
    idx = np.arange(n)
    vals = [np.linalg.norm(x, axis=1)]
    h = normalize(x)
    D = h @ h.T
    for radius in (1, 3, 8):
        left = D[idx, np.maximum(0, idx - radius)]
        right = D[idx, np.minimum(n - 1, idx + radius)]
        vals.extend([left, right, np.minimum(left, right), left - right])
    vals.extend([D.mean(1), D.std(1)])
    far = np.abs(idx[:, None] - idx[None, :]) > 35
    apart = np.where(far, D, -1.0)
    z = np.partition(apart, (-2, -10, -30, -100), axis=1)
    vals.extend(z[:, j] for j in (-1, -2, -10, -30, -100))
    for m in (0.94, 0.82, 0.68):
        vals.extend([np.log1p((D >= m).sum(1)), np.log1p((apart >= m).sum(1))])
    return stack(*vals), h


def extra_features(g, test, kind):
    path = ROOT / f"contrast/{kind}/{test}"
    meta = read(path / "fit.json")
    tr, val = split(test)
    assert tuple(meta["train"]) == tr and meta["valid"] == val and meta["test"] == test
    assert meta["sha"] == sha(path / "model.pt") and meta["protocol"] == sha(
        ROOT / "contrast_plan.json"
    )
    cache = {}
    for v in VERS:
        with np.load(path / f"{v}.npz") as z:
            assert str(z["episode"]) == v and tuple(z["train"]) == tr and str(z["owner"]) == test
            x = z["f"].astype("f4")
        ctx, z = relatives(x)
        cache[v] = (x, ctx, z)
    result = {}
    for key, group in g.items():
        parts = defaultdict(list)
        for r in group.q:
            x, ctx, z = cache[r["v"]]
            ii = np.array(r["t"])
            a, b = r["start"], r["end"]
            f = x[ii]
            xx = z[ii]
            m = z[a:b]
            d = xx @ m.T
            near = xx @ xx.T
            j = np.argmin(abs(ii - (a + b) / 2))
            h = represent(1 - near, j)
            freq = stack(
                d.mean(1),
                d.std(1),
                d.min(1),
                (d > 0.88).mean(1),
                (d > 0.68).mean(1),
                (d > 0.45).mean(1),
                ((d > 0.85) & (np.abs(ii[:, None] - np.arange(a, b)[None, :]) >= 4)).sum(1),
            )
            a0 = ctx[ii]
            ranked = matrix_stats(
                stack(
                    h[:, [0, 3, 4, 5]], freq[:, [0, 3, 4]], a0[:, [0, 1, 2, 5, 9, 13, 15, 19, 21]]
                )
            )
            parts["raw"].append(f)
            parts["context"].append(stack(a0, h, freq, ranked))
        result[key] = catparts(parts)
        check(result[key], len(group.t))
    return result


def linear(g, test, kind, f, names):
    xx, mu, sd = prep(f["fit"], f)
    xx = {k: center_rows(y, g[k].q) for k, y in xx.items()}
    x = xx["fit"].astype("f8")
    base = x.T @ x
    y = center_rows((g["fit"].y > 0).astype("f4"), g["fit"].q)
    rhs = x.T @ y
    grid = [1.0, 10.0, 100.0, 500.0, 2500.0, 10000.0]
    ws = []
    for a in grid:
        ws.append(solve(base + np.eye(len(base)) * a, rhs, assume_a="pos"))
    s = [quality(xx["val"] @ w, g["val"]) for w in ws]
    j = int(np.argmax(s))
    m = kind + "_frozen_linear"
    save(modelpath("contrast", m, test) / "params.npz", mu=mu, sd=sd, w=ws[j], names=names)
    output(
        "contrast",
        m,
        test,
        g,
        {k: z @ ws[j] for k, z in xx.items() if k != "fit"},
        dict(grid=grid, scores=s, best=grid[j], dim=len(names), method="within-list ridge"),
    )


def new_columns(old, extra, names, variant):
    raw = {
        "raw": ["raw"],
        "feature_only": ["raw", "context"],
        "context": ["context"],
        "all_plus": ["raw", "context"],
    }[variant]
    base = variant in ("context", "all_plus")
    values = {
        k: np.ascontiguousarray(np.column_stack(([x] if base else []) + [extra[k][j] for j in raw]))
        for k, x in old.items()
    }
    n = (list(names) if base else []) + [
        f"image_{j}_{i}" for j in raw for i in range(extra["fit"][j].shape[1])
    ]
    return values, tuple(n)


def process(job):
    test, kinds = job
    st = time.monotonic()
    opts("cpu")
    with threadpool_limits(limits=1):
        g = fold(test)
        X = {k: v.matrix("gist")[0] for k, v in g.items()}
        cols = g["fit"].matrix("gist")[1]
        for kind in kinds:
            extra = extra_features(g, test, kind)
            for mode in ("feature_only", "context", "all_plus"):
                name = kind + "_" + mode
                if dest("contrast", name, test).is_file():
                    continue
                z, names = new_columns(X, extra, cols, mode)
                if mode == "feature_only":
                    linear(g, test, kind, z, names)
                by = defaultdict(list)
                for seed in SEEDS:
                    alias = name + "_" + str(seed)
                    path = dest("contrast_members", alias, test)
                    if not path.exists():
                        tree(
                            g,
                            test,
                            "contrast_members",
                            "gist",
                            "binary",
                            z,
                            names,
                            seed,
                            label=alias,
                            kwargs=dict(feature_fraction=0.47, num_threads=1),
                        )
                    with np.load(path) as p:
                        for t in ("val", "test", "auto"):
                            by[t].append(p[t])
                output(
                    "contrast",
                    name,
                    test,
                    g,
                    {t: np.mean(a, axis=0) for t, a in by.items()},
                    dict(dim=len(names), variant=mode, seeds=SEEDS, encoder=kind),
                )
            alias = kind + "_set"
            if not dest("contrast", alias, test).is_file():
                tf = lambda d, x, n: new_columns(x, extra, n, "all_plus")
                fitnet(
                    g,
                    test,
                    "contrast",
                    "set_gist_mix",
                    SEEDS[:3],
                    read(ROOT / "first_plan.json")["neural"]["steps"],
                    "cpu",
                    transform=tf,
                    alias=alias,
                )
            print(test, kind, len(names), round(time.monotonic() - st, 2), flush=True)
    return test


def evaluate_all():
    per = []
    stats = []
    contrasts = {}
    names = ["bag/binary_gist", "second/pair", "extra/set_gist_mix"]
    features = ["frozen_linear", "feature_only", "context", "all_plus", "set"]
    names += ["contrast/" + k + "_" + w for k in P0["architectures"] for w in features]
    for name in names:
        for mix in [False, True] if name.startswith("contrast/") else [False]:
            label = name + ("_mix" if mix else "")
            rr = []
            aa = []
            clean = []
            for v in VERS:
                ref = layout(v)
                q = layout(v, "auto")
                x = loadscore(v, name)
                z = loadscore(v, name, "auto")
                if mix:
                    x = pergroup(ref, x) + pergroup(ref, loadscore(v, "second/pair"))
                    z = pergroup(q, z) + pergroup(q, loadscore(v, "second/pair", "auto"))
                r = evaluate(v, order(ref, x))
                c = evaluate(v, order(ref, x), True)
                a = evaluate_auto(v, q, top(q, order(q, z)))
                per.append(
                    dict(
                        model=label,
                        v=v,
                        n3=r["n3"],
                        p1=r["p1"],
                        clean=c["n3"],
                        auto=a["n3"],
                        hits=a["recovered"],
                        similar=a["similar"],
                    )
                )
                rr.append(r)
                aa.append(a)
                clean.append(c)
            y = summary(rr)
            b = aggregate(aa)
            stats.append(
                dict(
                    model=label,
                    n3=y["n3"],
                    p1=y["p1"],
                    r3=y["r3"],
                    clean=summary(clean)["n3"],
                    auto=b["n3"],
                    hits=b["recovered"],
                    similar=b["similar"],
                )
            )
            print(label, round(y["n3"], 4), round(b["n3"], 4), b["recovered"])
    for feature in features:
        x = {}
        for f in ("n3", "auto", "hits"):
            get = lambda m: np.array([r[f] for r in per if r["model"] == m])
            scores = get("contrast/temporal_" + feature)
            ctrl = get("contrast/random_" + feature)
            orig = get("bag/binary_gist")
            x[f] = {"random": paired(scores - ctrl), "base": paired(scores - orig)}
        contrasts[feature] = x
    write_csv(OUT / "overall.csv", stats)
    write_csv(OUT / "per_episode.csv", per)
    dump(OUT / "summary.json", dict(scores=stats, deltas=contrasts), True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--kinds", nargs="+", default=P0["architectures"])
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    a = p.parse_args()
    if not a.eval:
        with ProcessPoolExecutor(a.jobs) as pool:
            list(pool.map(process, [(v, a.kinds) for v in VERS]))
    if not a.fit_only:
        evaluate_all()
