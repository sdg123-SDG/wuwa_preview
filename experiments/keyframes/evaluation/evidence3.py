"""Validation policy and separate information coverage audit. This script never trains the ranker."""

from information3 import *
from common import REF
from deployed3 import *
from devpolicy3 import extraction
from jitter3 import score_jitter
from concurrent.futures import ProcessPoolExecutor

P = read(ROOT / "card_protocol.json")


@lru_cache(maxsize=1)
def audited():
    with np.load(REF) as z:
        valid = (
            np.isin(z["label_source"], ["accept", "edit"])
            & (z["screen_status"] == "reviewed")
            & np.isin(z["human_label"], [x for i, x in enumerate(CLASSES) if i not in SKIP])
        )
        v = np.char.replace(z["video"][valid], "v", "")
        t = z["rep_t"][valid]
        label = z["human_label"][valid]
        s = z["text"][valid]
        fixed = z["text_fixed"][valid]
        assert len(t) == 935 and (fixed != "").sum() == 4
    return v, t, label, np.where(fixed != "", fixed, s)


def keys(v, clean=False):
    vid, t, c, w = audited()
    r = refs(v)
    ends = np.array([q["end"] for q in r])
    out = defaultdict(list)
    for i in np.flatnonzero(vid == v):
        j = int(np.searchsorted(ends, t[i], side="right"))
        if clean and r[j]["status"] not in ("A", "B"):
            continue
        u = (j, norm(w[i]), CLASSES.index(c[i]))
        assert u[1]
        out[u].append(int(t[i]))
    return out


def measure(v, ts, gt, raw, typed, detail=False):
    secs = set(int(t) for t in ts)
    a = Counter()
    rows = []
    hits = set()
    assert len(secs) == len(ts)
    for (i, w, c), times in gt.items():
        r = refs(v)[i]
        rr = [t for t in range(r["start"], r["end"]) if t in secs]
        text = any(w in raw[t] for t in rr)
        matches = [t for t in rr if (w, c) in typed[t]]
        a.update(
            dict(
                count=1,
                text=int(text),
                typed=int(bool(matches)),
                time=int(bool(secs.intersection(times))),
            )
        )
        if matches:
            hits.add(i)
        if detail:
            rows.append(
                dict(
                    episode=v,
                    j=i,
                    start=r["start"],
                    category=CLASSES[c],
                    word=w,
                    ref_s=" ".join(map(str, times)),
                    found_text=int(text),
                    found_typed=int(bool(matches)),
                    hits=" ".join(map(str, matches)),
                )
            )
    if detail:
        return rows
    return dict(
        **a,
        images=len(secs),
        covered_chapters=len(hits),
        reference_chapters=len(set(k[0] for k in gt)),
        word_rate=a["text"] / max(1, a["count"]),
        typed_rate=a["typed"] / max(1, a["count"]),
    )


def score_auto(test, dev):
    v = split(test)[1] if dev else test
    q, j = score_jitter(test, "plain", dev)
    q0, g, _, _ = extraction(v, "bag/binary_gist", "extended", "medium", dev)
    assert np.array_equal(flat(q), flat(q0))
    z = 0.5 * pergroup(q, g) + 0.5 * pergroup(q, j)
    return q, z


def select_bonus(test):
    tr, val = split(test)
    raw, typed, imp = screen_words(val, tr)
    q, z = score_auto(test, True)
    gt = keys(val, clean=True)
    grid = []
    for a in P["strength"]:
        t = boost(val, q, z, imp, a)
        g = evaluate_auto(val, q, t, True)
        r = measure(val, sum(t, []), gt, raw, typed)
        grid.append(dict(alpha=a, n3=g["n3"], text=r["text"], typed=r["typed"], count=r["count"]))
    eligible = [x for x in grid if x["n3"] >= grid[0]["n3"] - 0.005 - 1.0e-10]
    win = max(eligible, key=lambda x: (x["typed"], x["n3"], -x["alpha"]))
    obj = dict(
        train=tr,
        test=test,
        valid=val,
        winner=win["alpha"],
        grid=grid,
        protocol=sha(ROOT / "card_protocol.json"),
    )
    dump(ROOT / f"decisions/card/{test}.json", obj, True)
    return win["alpha"]


def automatic(test):
    tr, val = split(test)
    alpha = select_bonus(test)
    v = test
    q, z = score_auto(test, False)
    raw, typed, imp = screen_words(test, tr)
    approved = keys(v)
    ref = refs(v)
    src = read(ROOT / f"release/inferred/v{test}/selections.json")
    std = [r["top"]["trees"] for r in src]
    planned = boost(v, q, z, imp, alpha)
    assert std == boost(v, q, z, imp, 0.0) and all(a[0] == b[0] for a, b in zip(std, planned))
    methods = {}
    trial = []
    wordrows = []
    allsec = list(range(dur(v)))
    methods["any_second"] = allsec
    methods["original_pool"] = flat(layout(v, "auto")).tolist()
    methods["expanded_pool"] = flat(q).tolist()
    methods["spaced"] = [
        r["t"][int(j)]
        for r in q
        for j in np.floor(
            (np.arange(min(3, len(r["t"]))) + 0.5) * len(r["t"]) / min(3, len(r["t"]))
        )
    ]
    mat = np.load(ROOT / f"seconds/{v}.npz")["ocr"]
    methods["most_words"] = sum(top(q, order(q, mat[flat(q), 2])), [])
    methods["original"] = sum(
        top(layout(v, "auto"), order(layout(v, "auto"), loadscore(v, "fixed", "auto"))), []
    )
    methods["compact_net"] = sum([r["top"]["full"] for r in src], [])
    for a in list(P["strength"]) + ["policy"]:
        use = alpha if a == "policy" else a
        label = "bonus_" + str(a)
        t = boost(v, q, z, imp, use)
        flat_t = sum(t, [])
        methods[label] = flat_t
        stats = evaluate_auto(v, q, t)
        x = measure(v, flat_t, approved, raw, typed)
        trial.append(dict(v=v, variant=label, weight=use, **stats, **x))
    ev = []
    details = []
    for method, ts in methods.items():
        res = measure(v, ts, approved, raw, typed)
        ev.append(dict(v=v, mode="auto", method=method, **res))
        if method in ("any_second", "expanded_pool", "bonus_0.0", "bonus_policy", "most_words"):
            details.extend(
                dict(method=method, **r) for r in measure(v, ts, approved, raw, typed, True)
            )
    save(ROOT / f"pred/coverage/{v}.npz", t=flat(q), chosen=np.array(sum(planned, [])), alpha=alpha)
    q0 = layout(v)
    g0 = {k: t for k, t in approved.items() if ref[k[0]]["status"] == "B"}
    old = historder(v)
    pair = order(q0, loadscore(v, "second/pair"))
    rchoices = {"frozen": [], "pair": [], "human": [], "pool": []}
    for r in test_labs(v, True):
        rchoices["pool"] += r["t"]
        rchoices["human"] += [t for t, b in zip(r["t"], r["g"]) if b > 0]
        for m, o in [("frozen", old), ("pair", pair)]:
            rchoices[m] += [r["t"][i] for i in o[r["j"]]]
    for m, ts in rchoices.items():
        ev.append(dict(v=v, mode="ref", method=m, **measure(v, ts, g0, raw, typed)))
    return ev, trial, details


DEN = ["count", "text", "typed", "time", "images", "covered_chapters", "reference_chapters"]


def report(results):
    ev, trial, details = [sum(rows, []) for rows in zip(*results)]
    points = []
    for mode, method in dict.fromkeys((x["mode"], x["method"]) for x in ev):
        seq = [r for r in ev if r["mode"] == mode and r["method"] == method]
        d = {k: sum(r[k] for r in seq) for k in DEN}
        d.update(
            word_rate=float(np.mean([r["word_rate"] for r in seq])),
            typed_rate=float(np.mean([r["typed_rate"] for r in seq])),
        )
        pts = dict(mode=mode, method=method, **d)
        points.append(pts)
        print(
            mode, method, d["images"], d["text"], d["typed"], d["count"], round(d["typed_rate"], 3)
        )
    grid = []
    for variant in dict.fromkeys(r["variant"] for r in trial):
        rr = [r for r in trial if r["variant"] == variant]
        x = aggregate(
            [{k: v for k, v in r.items() if k not in ("v", "variant", "weight")} for r in rr]
        )
        for k in DEN:
            x[k] = sum(r[k] for r in rr)
        grid.append(dict(variant=variant, **x))
        print(variant, round(x["n3"], 4), x["recovered"], x["typed"], round(x["distinct"], 3))
    dr = ROOT / "tables/evidence"
    dump(dr / "summary.json", dict(coverage=points, grid=grid), True)
    for k, r in [
        ("by_episode", ev),
        ("overall", points),
        ("policy", trial),
        ("grid", grid),
        ("audit_keys", details),
    ]:
        write_csv(dr / (k + ".csv"), r)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        res = list(pool.map(automatic, VERS))
    report(res)
