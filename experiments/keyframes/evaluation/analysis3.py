"""Paired tests and detailed sensitivity analysis for chapter selection, never used as input to a ranker."""

from deployed3 import *
from diversity3 import decode
from itertools import chain
from concurrent.futures import ProcessPoolExecutor
from math import comb

T = ROOT / "tables/analysis"
G = read(ROOT / "consensus_plan.json")["groups"]


def cmp(a):
    x = paired(a)
    d = np.asarray(a)
    n = len(d)
    assert n == 9
    x["minus_one_range"] = np.sort((sum(d) - d) / (n - 1))[[0, -1]].tolist()
    return x


def number_fields(rows, keys):
    return summary([{k: r[k] for k in keys} for r in rows])


def avref(v):
    q = layout(v)
    preds = [dict(np.load(ROOT / f"verification/reference_seeds/{tag}/{v}.npz")) for tag in G]
    baseline = historder(v)
    score = np.mean([d["pair"] for d in preds], 0)
    picks = dict(
        old=baseline,
        fixed=order(q, loadscore(v, "fixed")),
        pair=order(q, loadscore(v, "second/pair")),
        average=order(q, score),
        average_mmr=decode(v, q, score, ("mmr", 0.5)),
    )
    for i, tag in enumerate(G):
        picks["pair_" + tag] = order(q, preds[i]["pair"])
    out = []
    records = defaultdict(dict)
    for name, pick in picks.items():
        rows = evaluate(v, pick, breakdown=True)
        by = [r["picks"] for r in rows]
        exact = exact_reference(v, pick)
        clean = evaluate(v, pick, True)
        row = evaluate(v, pick)
        assert abs(row["b3"] - row["n3"]) < 1e-10
        out.append(
            dict(
                v=v,
                model=name,
                **row,
                clean=clean["n3"],
                exact=exact["exact"],
                sim=exact["similar"],
                equiv=exact["equivalent"],
                n=len(rows),
                budget=exact["budget"],
            )
        )
        for r in rows:
            records[r["j"]][name] = r
    detail = []
    for j, r in records.items():
        s = refs(v)[j]
        lab = [t for t, y in zip(s["t"], s["g"]) if y]
        key = dict(
            v=v,
            j=j,
            start=s["start"],
            end=s["end"],
            length=s["end"] - s["start"],
            topic=s["topic"],
            status=s["status"],
            number=len(s["t"]),
            human=" ".join(map(str, lab)),
            n=len(lab),
        )
        for name in ("old", "fixed", "pair", "average", "average_mmr"):
            key[name] = r[name]["n3"]
            key[name + "_picks"] = r[name]["picks"]
        key["mean_pair"] = float(np.mean([r["pair_" + t]["n3"] for t in G]))
        detail.append(key)
    return out, detail


def reference():
    raw = [avref(v) for v in VERS]
    rows = sum([a for a, b in raw], [])
    detail = sum([b for a, b in raw], [])
    fields = [k for k in rows[0] if k not in ("v", "model")]
    for v in VERS:
        src = [r for r in rows if r["v"] == v and r["model"].startswith("pair_")]
        assert len(src) == 5
        rows.append(dict(v=v, model="pair_mean", **number_fields(src, fields)))
    base = [r for r in rows if r["model"] == "old"]
    overall = []
    ds = {}
    for m in dict.fromkeys(r["model"] for r in rows):
        group = [r for r in rows if r["model"] == m]
        assert len(group) == 9 and [r["v"] for r in group] == list(VERS)
        s = number_fields(group, fields)
        for key in ("n", "exact", "sim", "equiv", "budget"):
            s[key] = sum(z[key] for z in group)
        delta = {
            k: cmp([r[k] - b[k] for r, b in zip(group, base)])
            for k in ("n3", "clean", "p1", "p3", "r3", "hit", "dup", "exact")
        }
        ds[m] = delta
        overall.append(dict(model=m, **s))
    assert len(detail) == 420
    official = read(ROOT / "tables/ref_repeat/comparison.json")
    assert (
        abs(
            next(r["n3"] for r in overall if r["model"] == "pair_mean")
            - next(r["n3"] for r in official["stats"] if r["model"] == "pair")
        )
        < 1e-9
    )
    write_csv(T / "reference.csv", rows)
    write_csv(T / "reference_by_chapter.csv", detail)
    dump(T / "reference.json", dict(summary=overall, changes=ds), True)
    return detail


def ablations(v):
    out = []
    q = layout(v)
    for family in ("first", "extra", "sweep", "pgl", "conv", "kernel", "bag", "second"):
        for d in sorted((ROOT / "scores" / family).iterdir()):
            if not d.is_dir():
                continue
            model = family + "/" + d.name
            cfg = read(d / f"{v}.json")
            data = loadscore(v, model)
            ref = evaluate(v, order(q, data))
            data = loadscore(v, model, "auto")
            u = layout(v, "auto")
            a = top(u, order(u, data))
            # No multi-sampling, re-ranking, or calibration in this comparison.
            pairs = match_intervals(u, refs(v))
            y = positives(v)
            seconds = sum(a, [])
            ep = []
            gold = set(y)
            for r in test_labs(v):
                ix = pairs.get(r["j"], (None, 0.0))[0]
                ep.append(credit(r, a[ix] if ix is not None else []))
            out.append(
                dict(
                    v=v,
                    model=model,
                    n3=ref["n3"],
                    p1=ref["p1"],
                    p3=ref["p3"],
                    r3=ref["r3"],
                    hit=ref["hit"],
                    dup=ref["dup"],
                    automatic=summary(ep)["n3"],
                    recovered=len(gold & set(seconds)),
                    parameters=cfg.get("nparam", 0),
                )
            )
    return out


def all_models():
    with ProcessPoolExecutor(8) as pool:
        rows = sum(list(pool.map(ablations, VERS)), [])
    stats = []
    for m in dict.fromkeys(r["model"] for r in rows):
        g = [r for r in rows if r["model"] == m]
        assert len(g) == 9
        s = number_fields(g, [k for k in g[0] if k not in ("v", "model")])
        s["recovered"] = sum(x["recovered"] for x in g)
        s["parameters"] = int(s["parameters"])
        stats.append(dict(model=m, **s))
    write_csv(T / "all_models.csv", stats)
    write_csv(T / "per_model_video.csv", rows)
    dump(T / "models.json", stats, True)
    print(len(stats), "methods, nine episodes each")


def raw_comparison():
    base = ROOT / "pilot_cv"
    if not base.exists():
        return
    counts = []
    for v in VERS:
        a = read(base / f"release/v{v}/chapters.json")
        b = read(ROOT / f"release/v{v}/chapters.json")
        assert [r["start"] for r in a] == [r["start"] for r in b]
        for old, new in zip(a, b):
            s = [x["second"] for x in old["images"]]
            t = [x["second"] for x in new["images"]]
            counts.append(
                dict(
                    v=v,
                    start=old["start"],
                    first_changed=int(s[0] != t[0]),
                    order_changed=int(s != t),
                    membership_changed=int(set(s) != set(t)),
                    replaced=3 - len(set(s) & set(t)),
                    brief_changed=int(old["seconds"] != new["seconds"]),
                )
            )
    write_csv(T / "pilot_comparison.csv", counts)
    totals = {k: sum(x[k] for x in counts) for k in counts[0] if k not in ("v", "start")}
    for k, root in (("pilot", base), ("corrected", ROOT)):
        totals[k] = dict(
            fixed=read(root / "tables/first/summary.json")["fixed"]["n3"],
            pair_score=next(
                r
                for r in read(root / "tables/ref_repeat/comparison.json")["stats"]
                if r["model"] == "pair"
            )["n3"],
            release_hits=next(
                r for r in read(root / "tables/brief/summary.json") if r["policy"] == "three"
            )["recovered"],
        )
    dump(T / "pilot.json", totals, True)


def markup():
    z = np.load(SNAP / "level3_chapter_frame.npz")
    roles = z["roles"] != ""
    group = z["group_id"] != ""
    d = Counter(zip(z["video"][group].tolist(), z["group_id"][group].tolist()))
    counts = dict(
        roles=Counter(z["roles"][roles].tolist()),
        role_by_video=Counter(z["video"][roles].tolist()),
        groups={"_".join(k): v for k, v in d.items()},
        total=int(group.sum()),
    )
    counts["nonuniform_grade"] = sum(len(set(r["g"]) - {0}) > 1 for v in VERS for r in test_labs(v))
    counts["multi"] = sum(sum(i > 0 for i in r["g"]) > 3 for v in VERS for r in test_labs(v))
    counts["modulo5"] = {
        m: sum(r["start"] % 5 == 0 for v in VERS for r in layout(v, m)) for m in ("ref", "auto")
    }
    dump(T / "notes.json", counts, True)


if __name__ == "__main__":
    reference()
    markup()
    raw_comparison()
    all_models()
