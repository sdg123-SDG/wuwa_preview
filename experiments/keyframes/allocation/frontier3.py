"""Display budget sweep, an independent assessment from the same first ranks. Never request the gold image count as a quota."""

from base3 import *
from brief3 import allocate, inputs
from allocator3 import cost_rows, solve
from deployed3 import evaluate_auto, aggregate
from evidence3 import measure, screen_words, keys
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits

A = ROOT / "tables/quality_curve"


def study(v):
    q, y, triples = inputs(v, ROOT / "consensus")
    raw, typed, imp = screen_words(v, split(v)[0])
    with np.load(ROOT / f"enhanced/v{v}/probabilities.npz") as z:
        assert np.array_equal(z["t"], flat(q))
        p = z["values"]
    fields = cost_rows(v, q, triples, p, typed, imp)
    saved = [r["seconds"] for r in read(ROOT / f"enhanced/v{v}/chapters.json")]
    with threadpool_limits(limits=1):
        results = []
        for lam in range(4, 13):
            target = round(lam * 0.25 * len(q))
            base = allocate(v, q, y, triples, "priority_text", budget=target, imp=imp)
            selected = base if lam in (4, 12) else optimum(q, triples, base, fields)
            if lam == 8:
                assert selected == saved
            assert sum(map(len, selected)) == target
            results.append(dict(average=lam * 0.25, base=base, quality_text=selected))
    dump(A / f"episodes/{v}.json", results)
    stats = []
    terms = keys(v)
    for r in results:
        for method in ("base", "quality_text"):
            t = r[method]
            obs = evaluate_auto(v, q, t)
            w = measure(v, sum(t, []), terms, raw, typed)
            stats.append(
                dict(
                    average=r["average"],
                    v=v,
                    method=method,
                    **obs,
                    words=w["text"],
                    typed=w["typed"],
                )
            )
    return stats


def optimum(q, triples, base, fields):
    # Identical integer program, arbitrary per-episode budget preserving prior prefix counts.
    return solve(q, triples, base, fields, "quality_text")[0]


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        rows = sum(list(pool.map(study, VERS)), [])
    stats = []
    for alpha, kind in dict.fromkeys((z["average"], z["method"]) for z in rows):
        rr = [
            {k: a for k, a in r.items() if k not in ("v", "method", "average")}
            for r in rows
            if r["average"] == alpha and r["method"] == kind
        ]
        yy = aggregate(rr)
        for k in ("words", "typed"):
            yy[k] = sum(r[k] for r in rr)
        stats.append(dict(average=alpha, method=kind, **yy))
        if kind == "quality_text":
            print(alpha, yy["proposed"], yy["recovered"], yy["typed"], round(yy["n3"], 4))
    write_csv(A / "per_episode.csv", rows)
    write_csv(A / "overview.csv", stats)
    dump(A / "report.json", stats, True)
