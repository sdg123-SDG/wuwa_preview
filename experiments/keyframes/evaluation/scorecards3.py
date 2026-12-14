"""After release: error attribution under full and fixed budgets and sensitivity to the matching convention."""

from analysis3 import cmp, T, number_fields
from deployed3 import *
from brief3 import inputs, allocate
from evidence3 import keys, measure, screen_words
from concurrent.futures import ProcessPoolExecutor
from metrics3 import ham
from collections import Counter


def uniques(r):
    return sorted(t for t, k in zip(r["t"], r["g"]) if k > 0)


def stamp(ts):
    return " ".join(map(str, ts))


def practical(v):
    tr, val = split(v)
    raw, typed, imp = screen_words(v, tr)
    gt = keys(v)
    regular = read(ROOT / f"release/v{v}/chapters.json")
    multi = read(ROOT / f"consensus/v{v}/chapters.json")
    q, y, z = inputs(v, ROOT / "consensus")
    a, sa, b = inputs(v, ROOT / "release")
    assert flat(q).tolist() == flat(a).tolist()
    assert all(r["t"] == j["t"] for r, j in zip(layout(v, "many_auto"), q))
    bonus = allocate(v, q, y, z, "priority_text", imp=imp)
    assert bonus == [r["seconds"] for r in multi]
    assert [r["seconds"] for r in regular] == allocate(v, a, sa, b, "priority_text", imp=imp)
    q0 = layout(v, "auto")
    variants = dict(
        original_fixed=(q0, top(q0, order(q0, loadscore(v, "fixed", "auto")))),
        original_pair=(q0, top(q0, order(q0, loadscore(v, "second/pair", "auto")))),
        original_bag=(q0, top(q0, order(q0, loadscore(v, "bag/binary_gist", "auto")))),
        one=(q, [t[:1] for t in z]),
        two=(q, [t[:2] for t in z]),
        three=(q, z),
        brief=(q, bonus),
        light_three=(a, b),
        light_two=(a, [t[:2] for t in b]),
        light_brief=(a, [r["seconds"] for r in regular]),
    )
    warn = {j for j, r in enumerate(multi) if r["review_no_picture"]}
    variants["if_suppressed"] = (q, [[] if j in warn else p for j, p in enumerate(z)])
    summaries = []
    truth = set(positives(v))
    topics = refs(v)
    for name, (qq, ts) in variants.items():
        row = evaluate_auto(v, qq, ts)
        clean = evaluate_auto(v, qq, ts, clean=True)
        labels = measure(v, sum(ts, []), gt, raw, typed)
        n = Counter(len(r) for r in ts)
        d = Counter()
        for i, row0 in enumerate(ts):
            if len(row0) < 2:
                continue
            ii, jj = np.triu_indices(len(row0), 1)
            hd = ham(h(v)[row0])[ii, jj]
            d.update(
                dict(
                    pairs=len(hd),
                    repeats=int((hd < 12).sum()),
                    close=int((hd <= 6).sum()),
                    multi=1,
                    chap_dup=int((hd < 12).any()),
                )
            )
        recoverable = sum(
            min(len(t), sum(k in truth for k in r["t"])) for r, t in zip(qq, ts, strict=True)
        )
        summaries.append(
            dict(
                v=v,
                method=name,
                **row,
                clean=clean["n3"],
                words=labels["text"],
                typed=labels["typed"],
                covered=labels["covered_chapters"],
                n0=n[0],
                n1=n[1],
                n2=n[2],
                n3pics=n[3],
                **{k: d[k] for k in ["pairs", "repeats", "close", "multi", "chap_dup"]},
                allocation_ceiling=recoverable,
            )
        )
    ords = {m: set(sum(t, [])) for m, (_, t) in variants.items()}
    avail = set(flat(q))
    oldpool = set(flat(q0))
    pairs = match_intervals(q, topics)
    agreement = readcsv(ROOT / f"consensus/inferred_trees/v{v}/agreement.csv")
    sensitivity = []
    traces = []
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        matching = match_intervals(q, topics, threshold)
        for kind in ("three", "brief", "two"):
            ts = variants[kind][1]
            rr = []
            correct = []
            for r in test_labs(v):
                ix, iou = matching.get(r["j"], (None, 0.0))
                delivered = ts[ix] if ix is not None else []
                n3 = credit(r, delivered)["n3"]
                ok = ix is not None and q[ix]["topic"] == r["topic"]
                rr.append(dict(credit=n3, with_topic=n3 * ok, iou=iou))
                if ok:
                    correct.append(n3)
            sensitivity.append(
                dict(
                    v=v,
                    threshold=threshold,
                    display=kind,
                    chapters=len(rr),
                    matched=sum(x["iou"] > 0 for x in rr),
                    matched_topic=len(correct),
                    n3=summary(rr)["credit"],
                    n3_topic=summary(rr)["with_topic"],
                )
            )
    for r in test_labs(v):
        ix, iou = pairs.get(r["j"], (None, 0.0))
        g = uniques(r)
        in_match = [t for t in g if ix is not None and t in q[ix]["t"]]
        att = z[ix] if ix is not None else []
        ac = credit(r, att)
        tag = credit(r, in_match[:3])["n3"]
        correct = ix is not None and q[ix]["topic"] == r["topic"]
        lost = (
            "hit"
            if ac["hit"]
            else "unmatched"
            if ix is None
            else "outside"
            if not in_match
            else "miss"
        )
        seq = variants["brief"][1][ix] if ix is not None else []
        e = credit(r, seq)
        repeated = len(set(g) & ords["three"])
        assert ac["n3"] <= tag + 1.0e-10
        traces.append(
            dict(
                v=v,
                j=r["j"],
                status=r["status"],
                topic=r["topic"],
                start=r["start"],
                end=r["end"],
                length=r["end"] - r["start"],
                num=len(g),
                reference=stamp(g),
                auto_index=(ix + 1) if ix is not None else 0,
                auto_topic=q[ix]["topic"] if ix is not None else "",
                topic_right=int(correct),
                iou=iou,
                proposal=stamp(att),
                brief=stamp(seq),
                available=stamp(in_match),
                old_pool=len(set(g) & oldpool),
                pool=len(set(g) & avail),
                global_found=repeated,
                global_short=len(set(g) & ords["brief"]),
                fixed_two=len(set(g) & ords["two"]),
                reason=lost,
                score=ac["n3"],
                short_score=e["n3"],
                p1=ac["p1"],
                coverage_limit=tag,
                support=int(agreement[ix]["first_support"]) if ix is not None else 0,
                note=int(ix in warn),
            )
        )
    assert sum(x["global_found"] for x in traces) == len(truth & ords["three"])
    # One row per automatic chapter, including those without a reference, for qualitative audit.
    reverse = {ix: j for j, (ix, iou) in pairs.items()}
    reviews = []
    for ix, (r, p) in enumerate(zip(multi, z)):
        j0 = reverse.get(ix)
        ref = topics[j0] if j0 is not None else None
        reviews.append(
            dict(
                v=v,
                index=ix + 1,
                start=r["start"],
                end=r["end_exclusive"],
                topic=r["topic"],
                count=r["count"],
                first=p[0],
                recommendation=stamp(r["seconds"]),
                rank=stamp(p),
                warning=int(ix in warn),
                support=int(agreement[ix]["first_support"]),
                choices=int(agreement[ix]["unique_first"]),
                ref_status=ref["status"] if ref else "",
                ref_topic=ref["topic"] if ref else "",
                reference_start=ref["start"] if ref else -1,
                topic_match=int(bool(ref) and ref["topic"] == r["topic"]),
                matched_first=int(bool(ref) and p[0] in uniques(ref)),
                any3=int(bool(ref) and bool(set(p) & set(uniques(ref)))),
            )
        )
    return summaries, sensitivity, traces, reviews


def run():
    with ProcessPoolExecutor(9) as pool:
        out = list(pool.map(practical, VERS))
    metrics, checks, queries, review = [sum(a, []) for a in zip(*out)]
    counts = "words typed covered n0 n1 n2 n3pics pairs repeats close multi chap_dup allocation_ceiling".split()
    overall = []
    sensitivity = []
    for m in dict.fromkeys(r["method"] for r in metrics):
        parts = [
            {k: x for k, x in r.items() if k not in ("v", "method")}
            for r in metrics
            if r["method"] == m
        ]
        assert len(parts) == 9
        record = aggregate(parts)
        for k in counts:
            record[k] = sum(d[k] for d in parts)
        record["global_duplicate"] = record["repeats"] / max(1, record["pairs"])
        overall.append(dict(method=m, **record))
        print(
            m,
            *[
                round(record[k], 4) if record[k] is not None else None
                for k in (
                    "n3",
                    "proposed",
                    "recovered",
                    "similar",
                    "typed",
                    "duplicate",
                    "global_duplicate",
                    "n1",
                    "n2",
                    "n3pics",
                )
            ],
        )
    for m, x in dict.fromkeys((r["display"], r["threshold"]) for r in checks):
        batch = [d for d in checks if d["display"] == m and d["threshold"] == x]
        sensitivity.append(
            dict(
                display=m,
                threshold=x,
                **number_fields(batch, ["n3", "n3_topic"]),
                matched=sum(d["matched"] for d in batch),
                correct=sum(d["matched_topic"] for d in batch),
            )
        )
    changes = {}
    for first, last in [
        ("original_fixed", "three"),
        ("original_bag", "three"),
        ("two", "brief"),
        ("light_three", "three"),
        ("light_brief", "brief"),
        ("light_two", "light_brief"),
    ]:
        dd = {}
        for f in ("n3", "hit", "recovered", "similar", "typed", "duplicate", "all_refs"):
            m = lambda k: np.array([r[f] for r in metrics if r["method"] == k])
            dd[f] = cmp(m(last) - m(first))
        changes[first + "_to_" + last] = dd
    ref = {(r["v"], int(r["j"])): r for r in readcsv(T / "reference_by_chapter.csv")}
    bins = defaultdict(list)
    for r in queries:
        x = ref[(r["v"], r["j"])]
        r.update(legacy=float(x["old"]), refrank=float(x["average"]), refpick=x["average_picks"])
        assert r["topic"] == x["topic"]
        bins["topic", r["topic"]].append(r)
        d = r["length"]
        bins[
            "duration",
            (
                "up_to_30"
                if d <= 30
                else "31_to_60"
                if d <= 60
                else "61_to_120"
                if d <= 120
                else "over_120"
            ),
        ].append(r)
        bins["labels", str(min(4, r["num"]))].append(r)
        if r["auto_index"]:
            bins["votes", str(r["support"])].append(r)
    groups = []
    for (family, kind), rr in sorted(bins.items()):
        cnt = Counter(x["reason"] for x in rr)
        groups.append(
            dict(
                group=family,
                name=kind,
                n=len(rr),
                episodes=len(set(x["v"] for x in rr)),
                **number_fields(
                    rr, ["legacy", "refrank", "score", "short_score", "coverage_limit", "p1"]
                ),
                **{
                    k: sum(r[k] for r in rr)
                    for k in (
                        "num",
                        "global_found",
                        "global_short",
                        "fixed_two",
                        "old_pool",
                        "pool",
                        "topic_right",
                    )
                },
                **{k: cnt[k] for k in ("hit", "unmatched", "outside", "miss")},
            )
        )
    statuses = Counter(x["ref_status"] or "unmatched" for x in review if x["warning"])
    by_reason = Counter(r["reason"] for r in queries)
    metrics_rows = {r["method"]: r for r in overall}
    assert sum(by_reason.values()) == 420 and len(review) == 507 and len(queries) == 420
    assert (
        abs(
            next(r["n3"] for r in sensitivity if r["display"] == "three" and r["threshold"] == 0.5)
            - metrics_rows["three"]["n3"]
        )
        < 1.0e-9
    )
    for part in ("release", "consensus"):
        v = read(ROOT / f"{part}/manifest.json")["total"]
        pr = "light_" if part == "release" else ""
        assert (
            v["images"] == metrics_rows[pr + "three"]["proposed"]
            and v["selected"] == metrics_rows[pr + "brief"]["proposed"]
        )
    for name, r in (
        ("budget", metrics),
        ("summary", overall),
        ("sensitivity", sensitivity),
        ("sensitivity_by_episode", checks),
        ("cases", queries),
        ("groups", groups),
        ("review", review),
    ):
        write_csv(T / (name + ".csv"), r)
    dump(
        T / "automatic.json",
        dict(
            summary=metrics_rows,
            changes=changes,
            sensitivity=sensitivity,
            reason=by_reason,
            by_group=groups,
            warnings=statuses,
        ),
        True,
    )
    print(by_reason, statuses)


if __name__ == "__main__":
    run()
