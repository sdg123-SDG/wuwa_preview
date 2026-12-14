"""Independent retrospective validation after committing past-only decisions. Unmatched reference chapters remain in the denominator."""

from chron_eval3 import *
from chron_train3 import OUT, SPEC
from metrics3 import ham, h
from information3 import screen_words
from evidence3 import keys, measure


def check(v):
    tr, val = windows(v)
    root = OUT(v)
    q = read(root / "candidates.json")
    picks = read(root / "decisions.json")
    raw, typed, _ = screen_words(v, tr, profile_path=rolepath(tr, v))
    gold = keys(v)
    rows = []
    for name, ts in picks.items():
        r = one(v, q, ts)
        info = measure(v, sum(ts, []), gold, raw, typed)
        hh = h(v)
        pairs = 0
        rep = 0
        for t in ts:
            a = ham(hh[t])[np.triu_indices(len(t), 1)]
            pairs += len(a)
            rep += int((a < 12).sum())
        rows.append(
            dict(
                v=v,
                name=name,
                **r,
                typed=info["typed"],
                text=info["text"],
                keys=info["count"],
                pairs=pairs,
                repeats=rep,
                one=sum(len(x) == 1 for x in ts),
                two=sum(len(x) == 2 for x in ts),
                three=sum(len(x) == 3 for x in ts),
            )
        )
    return rows


def stress():
    with ProcessPoolExecutor(5) as pool:
        rows = sum(list(pool.map(check, PLAN["targets"])), [])
    names = list(dict.fromkeys(r["name"] for r in rows))
    stats = []
    byname = {}
    for name in names:
        rr = [
            {k: a for k, a in r.items() if k not in ("name", "v")}
            for r in rows
            if r["name"] == name
        ]
        assert len(rr) == len(PLAN["targets"])
        d = aggregate(rr)
        for k in (
            "typed",
            "text",
            "keys",
            "pairs",
            "repeats",
            "one",
            "two",
            "three",
            "topic_matched",
        ):
            d[k] = sum(x[k] for x in rr)
        stats.append(dict(name=name, **d))
        byname[name] = rr
        if name.startswith("ensemble_"):
            print(
                name,
                d["proposed"],
                d["recovered"],
                d["similar"],
                d["typed"],
                round(d["n3"], 4),
                d["repeats"],
                d["pairs"],
            )
    deltas = {}
    for tag in SPEC["sets"] + ["ensemble"]:
        for base, goal in (
            ("orig_top", "both_top"),
            ("shift_top", "both_top"),
            ("both_two", "both_brief"),
        ):
            a = byname[tag + "_" + base]
            b = byname[tag + "_" + goal]
            deltas[tag + "_" + base] = {
                k: paired([y[k] - x[k] for x, y in zip(a, b)])
                for k in ("n3", "n3_topic", "p1", "recovered", "similar", "typed", "repeats")
            }
    folder = ROOT / "tables/chron_stress"
    dump(folder / "report.json", dict(stats=stats, deltas=deltas), True)
    write_csv(folder / "folds.csv", rows)
    write_csv(folder / "overall.csv", stats)


if __name__ == "__main__":
    stress()
