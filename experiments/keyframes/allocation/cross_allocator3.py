"""5x5 crossed analysis. The same nine episodes are the statistical unit, not 225 independent samples."""

from allocator_eval3 import *
from brief3 import inputs

G = read(ROOT / "allocator_repeat.json")["groups"]
WD = ROOT / "tables/allocation_stress"


def loadprobs(v, tag, q):
    root = ROOT / "rerank" if tag == "original" else ROOT / "rerank_repeats" / tag
    if tag != "original":
        assert read(root / "done.json")["control"] == sha(ROOT / "allocator_repeat.json")
    meta = read(root / f"second/{v}/meta.json")
    assert (
        tuple(meta["train"]) == split(v)[0]
        and meta["test"] == v
        and meta["validation"] == split(v)[1]
    )
    with np.load(root / f"second/{v}/auto.npz") as z:
        assert str(z["v"]) == v and np.array_equal(z["t"], flat(q))
        return np.where(z["index"] < 6, z["mix_6"], z["mix_99"])


def make(v):
    q, y, z = inputs(v, ROOT / "consensus")
    raw, typed, imp = screen_words(v, split(v)[0])
    allsets = {"consensus": (y, z)}
    for tag in G:
        with np.load(ROOT / f"verification/seed/{tag}/{v}.npz") as f:
            assert np.array_equal(f["t"], flat(q))
            s = f["trees"]
        allsets[tag] = (s, top(q, robust_orders(v, q, s, 0.5, 3)))
    out = {}
    for tag in G:
        p = loadprobs(v, tag, q)
        for key, (s, t) in allsets.items():
            props, details = propose(v, q, s, t, typed, imp, p, methods=("quality", "quality_text"))
            if tag == "original":
                ref = (
                    read(ROOT / f"allocation/{v}.json")["proposal"]
                    if key == "consensus"
                    else read(DIR / f"seed/{key}/{v}.json")["choices"]
                )
                assert all(x == ref[m] for m, x in props.items())
            out[(tag, key)] = props
    dump(WD / f"pred/{v}.json", {a + "_" + b: x for (a, b), x in out.items()})
    return q, raw, typed, out


def score(v):
    with threadpool_limits(limits=1):
        q, raw, typed, out = make(v)
        gt = keys(v)
        rows = []
        for (tag, seed), opts in out.items():
            for method, ts in opts.items():
                u = evaluate_auto(v, q, ts)
                m = measure(v, sum(ts, []), gt, raw, typed)
                repeated = sum(
                    int((ham(h(v)[t])[np.triu_indices(len(t), 1)] < 12).sum())
                    for t in ts
                    if len(t) > 1
                )
                rows.append(
                    dict(
                        v=v,
                        calibration=tag,
                        seed=seed,
                        method=method,
                        n3=u["n3"],
                        recovered=u["recovered"],
                        similar=u["similar"],
                        hit=u["hit"],
                        typed=m["typed"],
                        words=m["text"],
                        duplicate=u["duplicate"],
                        repeats=repeated,
                    )
                )
    return rows


def run():
    with ProcessPoolExecutor(9) as pool:
        items = sum(list(pool.map(score, VERS)), [])
    fields = "n3 recovered similar hit typed words duplicate repeats".split()

    def mean(batch):
        return {k: float(np.mean([r[k] for r in batch])) for k in fields}

    def merge(batch):
        r = mean(batch)
        for k in ("typed", "words", "recovered", "similar", "repeats"):
            r[k] = sum(u[k] for u in batch)
        return r

    allrows = []
    splitrows = []
    overview = []
    ds = {}
    for tag, seed, method in dict.fromkeys(
        (a["calibration"], a["seed"], a["method"]) for a in items
    ):
        data = [
            x for x in items if (x["calibration"], x["seed"], x["method"]) == (tag, seed, method)
        ]
        assert len(data) == 9
        allrows.append(dict(calibration=tag, seed=seed, method=method, **merge(data)))
    for mode in ("consensus", "cross"):
        mode_filter = lambda a: (a["seed"] == "consensus") == (mode == "consensus")
        for method in ("base", "quality", "quality_text"):
            examples = [x for x in allrows if x["method"] == method and mode_filter(x)]
            assert len(examples) == (5 if mode == "consensus" else 25)
            for v in VERS:
                rr = [x for x in items if x["v"] == v and x["method"] == method and mode_filter(x)]
                splitrows.append(dict(mode=mode, v=v, method=method, **mean(rr)))
            combined = mean(examples)
            overview.append(
                dict(
                    mode=mode,
                    method=method,
                    **combined,
                    min_hits=min(r["recovered"] for r in examples),
                    max_hits=max(r["recovered"] for r in examples),
                )
            )
            ds[mode + "_" + method] = {}
            for metric in fields:
                measure9 = lambda n: np.array(
                    [x[metric] for x in splitrows if x["mode"] == mode and x["method"] == n]
                )
                d = measure9(method) - measure9("base")
                ds[mode + "_" + method][metric] = paired(d)
            print(
                mode,
                method,
                *[round(combined[f], 5) for f in fields],
                overview[-1]["min_hits"],
                overview[-1]["max_hits"],
            )

    def good(mode):
        r = ds[mode + "_quality_text"]
        return (
            all(r[f]["mean"] >= -1.0e-9 for f in ["n3", "recovered", "typed"])
            and r["repeats"]["mean"] <= 1e-9
        )

    eligible = all(good(key) for key in ("consensus", "cross"))
    for name, z in (
        ("detail", items),
        ("per_episode", splitrows),
        ("per_seed", allrows),
        ("overview", overview),
    ):
        write_csv(WD / (name + ".csv"), z)
    dump(
        WD / "report.json",
        dict(
            stats=overview,
            delta=ds,
            eligible=bool(eligible),
            plan=sha(ROOT / "allocator_repeat.json"),
        ),
        True,
    )
    print("separate option supported", eligible)


if __name__ == "__main__":
    run()
