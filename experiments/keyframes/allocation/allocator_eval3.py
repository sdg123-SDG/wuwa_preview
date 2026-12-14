"""Assess constrained briefings; decisions are completed before loading any human records for scoring."""

from allocator3 import *
from evidence3 import keys, measure
from supported3 import top, robust_orders, evaluate_auto, aggregate, summary
from concurrent.futures import ProcessPoolExecutor
import math

DIR = ROOT / "tables/allocation"


def predictions(v):
    q, y, z = inputs(v, ROOT / "consensus")
    raw, typed, imp = screen_words(v, split(v)[0])
    t, p = stage_scores(v)
    assert np.array_equal(t, flat(q))
    fixed = read(ROOT / f"allocation/{v}.json")
    assert fixed["plan"] == sha(ROOT / "allocator_plan.json")
    planned = {"consensus": fixed["proposal"]}
    assert planned["consensus"]["base"] == [
        r["seconds"] for r in read(ROOT / f"consensus/v{v}/chapters.json")
    ]
    for tag in read(ROOT / "consensus_plan.json")["groups"]:
        with np.load(ROOT / f"verification/seed/{tag}/{v}.npz") as f:
            assert np.array_equal(f["t"], t)
            a = f["trees"]
        three = top(q, robust_orders(v, q, a, 0.5, 3))
        planned[tag], meta = propose(v, q, a, three, typed, imp, p)
        dump(DIR / f"seed/{tag}/{v}.json", dict(solver=meta, choices=planned[tag]))
    return planned


def evaluate(v):
    with threadpool_limits(limits=1):
        planned = predictions(v)
        q, _, _ = inputs(v, ROOT / "consensus")
        raw, typed, imp = screen_words(v, split(v)[0])
        audit = keys(v)
        rows = []
        for tag, batch in planned.items():
            for name, ts in batch.items():
                r = evaluate_auto(v, q, ts)
                a = measure(v, sum(ts, []), audit, raw, typed)
                n = Counter(len(t) for t in ts)
                extra = Counter()
                for t in ts:
                    if len(t) == 1:
                        continue
                    d = ham(h(v)[t])[np.triu_indices(len(t), 1)]
                    extra.update(
                        dict(repeats=int((d < 12).sum()), near=int((d <= 6).sum()), pairs=len(d))
                    )
                rows.append(
                    dict(
                        v=v,
                        tag=tag,
                        method=name,
                        **r,
                        typed=a["typed"],
                        words=a["text"],
                        covered=a["covered_chapters"],
                        ones=n[1],
                        two=n[2],
                        threes=n[3],
                        **extra,
                    )
                )
        return rows


def run():
    with ProcessPoolExecutor(9) as pool:
        rows = sum(list(pool.map(evaluate, VERS)), [])
    tab = []
    diff = {}
    mean = []

    def met(r):
        return {k: v for k, v in r.items() if k not in ("method", "tag", "v")}

    for key in dict.fromkeys((r["tag"], r["method"]) for r in rows):
        group = [met(r) for r in rows if (r["tag"], r["method"]) == key]
        assert len(group) == 9
        a = aggregate(group)
        for f in ("typed", "words", "covered", "ones", "two", "threes", "repeats", "near", "pairs"):
            a[f] = sum(x[f] for x in group)
        a["global_dup"] = a["repeats"] / a["pairs"]
        tab.append(dict(tag=key[0], method=key[1], **a))
    for by in ("consensus", "mean"):
        for kind in ["base"] + M:
            ok = lambda r: (by == "consensus") == (r["tag"] == "consensus")
            avg = summary([met(x) for x in tab if x["method"] == kind and ok(x)])
            mean.append(dict(tag=by, method=kind, **avg))
            changes = {}
            for k in (
                "recovered",
                "n3",
                "hit",
                "similar",
                "typed",
                "words",
                "duplicate",
                "repeats",
            ):
                pick = lambda m: np.array(
                    [
                        np.mean([r[k] for r in rows if r["method"] == m and r["v"] == v and ok(r)])
                        for v in VERS
                    ]
                )
                changes[k] = paired(pick(kind) - pick("base"))
            diff[by + "_" + kind] = changes
            print(
                by,
                kind,
                *[
                    round(avg[f], 4)
                    for f in (
                        "n3",
                        "recovered",
                        "similar",
                        "typed",
                        "words",
                        "duplicate",
                        "repeats",
                        "pairs",
                    )
                ],
            )
    b = diff["consensus_quality"]
    c = diff["mean_quality"]
    qualifies = (
        b["recovered"]["mean"] > 0
        and b["n3"]["mean"] >= 0
        and b["typed"]["mean"] >= 0
        and b["repeats"]["mean"] <= 0
        and c["recovered"]["mean"] >= 0
    )
    print("eligible", qualifies)
    for name, data in (("per_episode", rows), ("per_seed", tab), ("overview", mean)):
        write_csv(DIR / (name + ".csv"), data)
    dump(DIR / "report.json", dict(summary=mean, changes=diff, eligible=bool(qualifies)), True)


if __name__ == "__main__":
    run()
