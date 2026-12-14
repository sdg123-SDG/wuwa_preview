"""Matched-ranker evaluation for the added category and predicted topic terms."""

from shift_context3 import *
from chron_eval3 import one
from chron_summary3 import keys, measure, screen_words, ham, h, aggregate
from supported3 import robust_orders
from deployed3 import top

ROOTDATA = ROOT / "tables/shift_context"


def eval_one(job):
    scope, te = job
    path = DEST / scope / te
    if scope == "loeo":
        tr, val = split(te)
        q = read(ROOT / f"consensus/inferred_trees/v{te}/selections.json")
        expected = [
            [int(z["second"]) for z in r["images"]]
            for r in read(ROOT / f"consensus/v{te}/chapters.json")
        ]
        source_path = None
    else:
        tr, val = windows(te)
        q = read(OUT(te) / "candidates.json")
        expected = read(OUT(te) / "decisions.json")["ensemble_both_top"]
        source_path = rolepath(tr, te)
    raw, typed, _ = screen_words(te, tr, profile_path=source_path)
    gt = keys(te)
    hh = h(te)
    spec = read(path / "chosen.json")
    assert (tuple(spec["train"]), spec["valid"]) == (tr, val) and spec["plan"] == sha(
        ROOT / "shift_context_plan.json"
    )
    rows = []
    outputs = {}
    with np.load(path / "scores.npz") as z:
        assert np.array_equal(z["t"], flat(q))
        a, b, c = z["base"], z["prior"], z["new"]
    for method, s in [
        ("old", 0.5 * (a + b)),
        ("new", 0.5 * (a + c)),
        ("half", 0.5 * a + 0.25 * (b + c)),
        ("plain", b),
        ("rich", c),
    ]:
        for tag, y in zip([*CTX["groups"], "ensemble"], [*s, s.mean(0)], strict=True):
            ts = top(q, robust_orders(te, q, y, 0.5, 3))
            if tag == "ensemble" and method == "old":
                assert ts == expected, te
            outputs[tag + "." + method] = ts
            k = one(te, q, ts)
            m = measure(te, sum(ts, []), gt, raw, typed)
            dist = [ham(hh[t])[np.triu_indices(len(t), 1)] for t in ts]
            rows.append(
                dict(
                    scope=scope,
                    te=te,
                    tag=tag,
                    method=method,
                    **k,
                    typed=m["typed"],
                    total=m["count"],
                    repeats=int(sum((z < 12).sum() for z in dist)),
                    pairs=sum(map(len, dist)),
                    changed=sum(p != f for p, f in zip(ts, expected)),
                )
            )
    dump(path / "selections.json", outputs)
    return rows


def main():
    jobs = [
        (scope, v)
        for scope in CTX["stages"]
        for v in (VERS if scope == "loeo" else PLAN["targets"])
    ]
    with ProcessPoolExecutor(10) as pool:
        rows = sum(list(pool.map(eval_one, jobs)), [])
    groups = defaultdict(list)
    stats = []
    deltas = []
    passed = {}
    for d in rows:
        groups[d["scope"], d["tag"], d["method"]].append(
            {k: v for k, v in d.items() if k not in ("scope", "te", "tag", "method")}
        )
    for (scope, tag, method), t in groups.items():
        r = aggregate(t)
        for k in ("typed", "total", "repeats", "pairs", "changed", "topic_matched"):
            r[k] = sum(a[k] for a in t)
        stats.append(dict(scope=scope, tag=tag, method=method, **r))
        if tag == "ensemble":
            print(
                scope,
                method,
                round(r["n3"], 4),
                r["recovered"],
                r["similar"],
                r["typed"],
                r["repeats"],
            )
            if method in ("new", "half", "rich"):
                base = groups[scope, tag, "plain" if method == "rich" else "old"]
                delta = {
                    k: paired([a[k] - b[k] for a, b in zip(t, base, strict=True)])
                    for k in ("n3", "n3_topic", "recovered", "similar", "typed", "repeats")
                }
                deltas.append(dict(scope=scope, method=method, **delta))
                if method == "new":
                    passed[scope] = bool(
                        delta["n3"]["mean"] > 0
                        and all(delta[k]["mean"] >= 0 for k in ("recovered", "similar", "typed"))
                        and delta["repeats"]["mean"] <= 0
                    )
    write_csv(ROOTDATA / "by_episode.csv", rows)
    write_csv(ROOTDATA / "overall.csv", stats)
    dump(
        ROOTDATA / "summary.json",
        dict(results=stats, paired=deltas, checks=passed, complete=all(passed.values())),
        True,
    )


if __name__ == "__main__":
    main()
