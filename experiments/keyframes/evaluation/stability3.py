"""Seed and episode variation. Pair by episode FIRST, never treat 45 overlapping folds as independent."""

from brief3 import *
from evidence3 import measure, keys, aggregate, evaluate_auto
from supported3 import top, robust_orders, summary
from concurrent.futures import ProcessPoolExecutor

GROUPS = ("original", "B", "C", "D", "E")
BUDGETS = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0)


def worker(v):
    q, _, ts = inputs(v)
    raw, typed, imp = screen_words(v, split(v)[0])
    truth = keys(v)
    items = []
    for tag in GROUPS:
        z = np.load(ROOT / f"verification/seed/{tag}/{v}.npz")
        assert np.array_equal(z["t"], flat(q))
        y = z["trees"]
        chosen = top(q, robust_orders(v, q, y, 0.5, 3))
        tests = {
            name: allocate(v, q, y, chosen, name, imp=imp)
            for name in [
                "one",
                "two",
                "three",
                "priority_count",
                "priority_keep",
                "priority_text",
                "priority_focus",
                "distinct",
            ]
        }
        if tag == "original":
            assert chosen == ts
        for a in BUDGETS:
            tests[f"target{a:.2f}"] = allocate(
                v, q, y, chosen, "priority_text", budget=round(a * len(q)), imp=imp
            )
        for m, t in tests.items():
            stats = evaluate_auto(v, q, t)
            obs = measure(v, sum(t, []), truth, raw, typed)
            stat = dict(
                **stats,
                words=obs["text"],
                typed=obs["typed"],
                typed_rate=obs["typed_rate"],
                covered=obs["covered_chapters"],
            )
            items.append(dict(v=v, seed=tag, model=m, **stat))
    return items


def summarize_budget(rows):
    by = []
    means = []
    episode = []
    names = list(dict.fromkeys(x["model"] for x in rows))
    for name in names:
        for tag in GROUPS:
            rr = [
                {k: v for k, v in r.items() if k not in ("v", "seed", "model")}
                for r in rows
                if r["model"] == name and r["seed"] == tag
            ]
            assert len(rr) == 9
            agg = aggregate(rr)
            for k in ("words", "typed", "covered"):
                agg[k] = sum(x[k] for x in rr)
            by.append(dict(model=name, seed=tag, **agg))
        avg = summary(
            [
                {k: v for k, v in r.items() if k not in ("model", "seed")}
                for r in by
                if r["model"] == name
            ]
        )
        means.append(dict(model=name, **avg))
        if not name.startswith("target"):
            print(
                name,
                *[
                    round(avg[k], 4) if avg[k] != None else None
                    for k in (
                        "n3",
                        "proposed",
                        "recovered",
                        "similar",
                        "typed",
                        "all_precision",
                        "duplicate",
                    )
                ],
            )
        for v in VERS:
            keys = [
                {k: x for k, x in r.items() if k not in ("v", "seed", "model")}
                for r in rows
                if r["model"] == name and r["v"] == v
            ]
            episode.append(dict(model=name, v=v, **summary(keys)))
    delta = {}
    for alternative in ("priority_count", "priority_keep", "priority_text", "priority_focus"):
        p = {}
        vals = {}
        for k in ("n3", "recovered", "typed", "duplicate", "hit", "precision"):
            get = lambda m: np.array([x[k] for x in episode if x["model"] == m])
            vals[k] = paired(get(alternative) - get("two"))
        delta[alternative] = vals
    dr = ROOT / "tables/brief_repeat"
    for name, r in (("raw", rows), ("per_episode", episode), ("per_seed", by), ("overall", means)):
        write_csv(dr / (name + ".csv"), r)
    dump(dr / "report.json", dict(means=means, delta=delta), True)


def summarize_ref():
    rows = readcsv(ROOT / "tables/ref_repeat/per_episode.csv")
    old = readcsv(ROOT / "audit/frozen.csv")
    fields = ("n3", "p1", "p3", "r3", "hit", "distinct", "dup")
    details = []
    stats = []
    ci = {}
    for model in ("fixed", "bag", "pair", "pair_mmr"):
        summaries = []
        for v in VERS:
            s = [
                {k: float(x[k]) for k in fields}
                for x in rows
                if x["v"] == v and x["model"] == model
            ]
            assert len(s) == 5
            sm = summary(s)
            summaries.append(sm)
            details.append(dict(v=v, model=model, **sm))
        baseline = [next(r for r in old if r["v"] == v) for v in VERS]
        ci[model] = {
            k: paired([s[k] - float(b[k]) for s, b in zip(summaries, baseline)]) for k in fields
        }
        stats.append(dict(model=model, **summary(summaries)))
    root = ROOT / "tables/ref_repeat"
    write_csv(root / "mean_per_episode.csv", details)
    dump(root / "comparison.json", dict(stats=stats, ci=ci), True)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        rows = sum(list(pool.map(worker, VERS)), [])
    summarize_budget(rows)
    summarize_ref()
