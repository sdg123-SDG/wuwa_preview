"""Verify display budget, prefix and diversity before tabulating temporal outcomes."""

from chron_summary3 import *
from chron_proxy3 import POLICY


def score(v):
    tr, va = windows(v)
    base = OUT(v)
    q = read(base / "candidates.json")
    originals = read(base / "decisions.json")
    new = read(WORK / v / "optimized/solutions.json")
    profiles = keys(v)
    raw, typed, _ = screen_words(v, tr, profile_path=rolepath(tr, v))
    for tag in [*POLICY["groups"], "ensemble"]:
        new[tag + ".prior.base"] = originals[f"{tag}_both_brief"]
    rows = []
    hh = h(v)
    for key, ts in new.items():
        rank, fit, method = key.split(".")
        baseline = originals[f"{rank}_both_brief"]
        assert sum(map(len, ts)) == 2 * len(q) and Counter(map(len, ts)) == Counter(
            map(len, baseline)
        )
        r = one(v, q, ts)
        a = measure(v, sum(ts, []), profiles, raw, typed)
        d = [ham(hh[t])[np.triu_indices(len(t), 1)] for t in ts]
        rows.append(
            dict(
                v=v,
                rank=rank,
                fit=fit,
                method=method,
                **r,
                typed=a["typed"],
                total=a["count"],
                pairs=sum(map(len, d)),
                repeats=int(sum((x < 12).sum() for x in d)),
                moves=sum(a != b for a, b in zip(ts, baseline)),
            )
        )
    return rows


def main():
    with ProcessPoolExecutor(5) as pool:
        rows = sum(list(pool.map(score, PLAN["targets"])), [])
    summary = []
    stats = []
    roll = defaultdict(list)
    for a in rows:
        roll[(a["rank"], a["fit"], a["method"])].append(
            {k: v for k, v in a.items() if k not in ("v", "rank", "fit", "method")}
        )
    for (r, g, m), rr in roll.items():
        z = aggregate(rr)
        for k in ["typed", "total", "moves", "repeats", "pairs"]:
            z[k] = sum(a[k] for a in rr)
        summary.append(dict(rank=r, fit=g, method=m, **z))
        if r == "ensemble" and g in ("original", "prior"):
            print(g, m, z["recovered"], z["similar"], z["typed"], z["repeats"], round(z["n3"], 4))
    changes = {}
    for m in ["base", *POLICY["arms"]]:
        for tag in ["ensemble", "crossed"]:
            data = [
                r
                for r in summary
                if (r["rank"] == "ensemble") == (tag == "ensemble") and r["method"] == m
            ]
            stats.append(
                dict(
                    method=m,
                    tag=tag,
                    n=len(data),
                    lo=min(d["recovered"] for d in data),
                    hi=max(d["recovered"] for d in data),
                    **{
                        k: float(np.mean([d[k] for d in data]))
                        for k in ("n3", "recovered", "similar", "typed", "repeats", "moves")
                    },
                )
            )
        if m == "base":
            continue
        orig = roll["ensemble", "prior", "base"]
        model = roll["ensemble", "original", m]
        changes[m] = {
            k: paired([b[k] - a[k] for a, b in zip(orig, model)])
            for k in ("recovered", "similar", "n3", "typed", "repeats")
        }
    out = ROOT / "tables/chron_stress"
    write_csv(out / "allocation_folds.csv", rows)
    write_csv(out / "allocation.csv", summary)
    dump(out / "allocation.json", dict(overview=stats, estimates=changes, results=summary), True)


if __name__ == "__main__":
    main()
