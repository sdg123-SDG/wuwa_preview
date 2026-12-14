"""Display-level analysis after freezing all alternative shortlists."""

from shortlist3 import *
from chron_eval3 import one
from evidence3 import keys, measure
from deployed3 import aggregate


def evaluate(job):
    scope, v = job
    record = read(DIR / scope / (v + ".json"))
    assert record["plan"] == sha(ROOT / "shortlist_plan.json")
    q, s, base, p, (raw, typed, _) = inputs(scope, v)
    truth = keys(v)
    hh = h(v)
    cache = {}
    rows = []
    for key, proposals in record["predictions"].items():
        tag, budget, arm = key.split(".")
        org = base[budget]
        assert len(q) == len(proposals)
        item = tuple(tuple(x) for x in proposals)
        if item not in cache:
            r = one(v, q, proposals)
            info = measure(v, sum(proposals, []), truth, raw, typed)
            d = [ham(hh[t])[np.triu_indices(len(t), 1)] for t in proposals]
            cache[item] = dict(
                **r,
                typed=info["typed"],
                total=info["count"],
                pairs=sum(map(len, d)),
                repeats=int(sum((a < 12).sum() for a in d)),
            )
        metrics = cache[item]
        rows.append(
            dict(
                scope=scope,
                v=v,
                tag=tag,
                budget_name=budget,
                arm=arm,
                changes=sum(a != b for a, b in zip(proposals, org)),
                first=sum(a[0] != b[0] for a, b in zip(proposals, org)),
                swaps=sum(set(a) != set(b) for a, b in zip(proposals, org)),
                **metrics,
            )
        )
    for row in rows:
        if row["arm"] not in ("probability", "order"):
            continue
        a = next(z for z in rows if z["budget_name"] == row["budget_name"] and z["arm"] == "raw")
        assert all(
            row[k] == a[k]
            for k in ["recovered", "similar", "pairs", "proposed", "typed", "repeats", "hit", "r3"]
        )
    return rows


def main():
    with ProcessPoolExecutor(7) as pool:
        rows = sum(list(pool.map(evaluate, jobs())), [])
    grp = defaultdict(list)
    stats = []
    delta = {}
    for z in rows:
        grp[z["scope"], z["tag"], z["budget_name"], z["arm"]].append(
            {k: a for k, a in z.items() if k not in ("scope", "v", "tag", "budget_name", "arm")}
        )
    for (scope, tag, view, arm), rr in grp.items():
        x = aggregate(rr)
        for k in [
            "typed",
            "total",
            "pairs",
            "repeats",
            "changes",
            "first",
            "swaps",
            "topic_matched",
        ]:
            x[k] = sum(r[k] for r in rr)
        stats.append(dict(scope=scope, tag=tag, budget_name=view, arm=arm, **x))
        if tag == "mean":
            print(
                scope,
                view,
                arm,
                *(
                    round(x[k], 4)
                    for k in [
                        "n3",
                        "p1",
                        "recovered",
                        "similar",
                        "typed",
                        "repeats",
                        "first",
                        "swaps",
                    ]
                ),
            )
            raw = grp[scope, tag, view, "raw"]
            delta[f"{scope}.{view}.{arm}"] = {
                k: paired([b[k] - a[k] for a, b in zip(raw, rr, strict=True)])
                for k in ("n3", "n3_topic", "p1", "recovered", "similar", "typed", "repeats")
            }
    verdict = {}
    for view in ["full", "brief"]:
        for arm in SPEC["arms"][1:]:
            checks = []
            for scope in ("loeo", "chrono"):
                effect = delta[f"{scope}.{view}.{arm}"]
                ok = (
                    effect["n3"]["mean"] > 0
                    and all(effect[k]["mean"] >= 0 for k in ("p1", "recovered", "similar", "typed"))
                    and effect["repeats"]["mean"] <= 0
                )
                checks.append(bool(ok))
            verdict[view + "." + arm] = all(checks)
    path = ROOT / "tables/shortlist"
    write_csv(path / "per_episode.csv", rows)
    write_csv(path / "average.csv", stats)
    dump(path / "results.json", dict(results=stats, changes=delta, criteria=verdict), True)
    print(verdict)


if __name__ == "__main__":
    main()
