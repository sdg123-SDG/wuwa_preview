"""Model variance experiment. No seed search. Preserve all five original fits alongside their equal-weight average."""

from supported3 import *
from brief3 import inputs, allocate
from evidence3 import keys, measure, screen_words

C = read(ROOT / "consensus_plan.json")
S = C["groups"]
OUT = ROOT / "tables/consensus"


def compare(v):
    q, y, standard = inputs(v)
    raw, typed, imp = screen_words(v, split(v)[0])
    truth = keys(v)
    trees = []
    full = []
    reference = []
    for tag in S:
        with np.load(ROOT / f"verification/seed/{tag}/{v}.npz") as z:
            assert np.array_equal(flat(q), z["t"])
            trees.append(z["trees"])
            full.append(z["full"])
        with np.load(ROOT / f"verification/reference_seeds/{tag}/{v}.npz") as z:
            reference.append(z["pair"])
    candidates = dict(
        trees=np.mean(trees, 0), full=np.mean(full, 0), hybrid=np.mean(trees + full, 0)
    )
    for j, tag in enumerate(S):
        candidates["minus_" + tag] = np.mean([a for i, a in enumerate(trees) if i != j], 0)
    rows = []
    ref = []
    data = {}
    modelsets = []
    for j, tag in enumerate(S):
        group = top(q, robust_orders(v, q, trees[j], 0.5, 3))
        if tag == "original":
            assert group == standard
        modelsets.append(group)
    for k, z in candidates.items():
        selected = top(q, robust_orders(v, q, z, 0.5, 3))
        data[k] = selected
        for m, a in (
            ("three", selected),
            ("brief", allocate(v, q, z, selected, "priority_text", imp=imp)),
        ):
            perf = evaluate_auto(v, q, a)
            obs = measure(v, sum(a, []), truth, raw, typed)
            rows.append(
                dict(model=k, display=m, v=v, **perf, typed=obs["typed"], words=obs["text"])
            )
    for j in range(6):
        y = (
            np.mean(reference, 0)
            if j == 5
            else np.mean([a for i, a in enumerate(reference) if i != j], 0)
        )
        ref.append(
            dict(
                v=v,
                model="average" if j == 5 else "minus_" + S[j],
                **evaluate(v, order(layout(v), y)),
            )
        )
    counts = []
    for i, chap in enumerate(q):
        first = Counter(r[i][0] for r in modelsets)
        all3 = Counter(t for r in modelsets for t in r[i])
        counts.append(
            dict(
                v=v,
                j=i,
                start=chap["start"],
                first_unique=len(first),
                top3_unique=len(all3),
                unanimous=int(len(first) == 1),
                same_set=int(len(all3) == 3),
                chosen_first_votes=first[data["trees"][i][0]],
                chosen_votes=sum(all3[t] for t in data["trees"][i]) / 3.0,
                all_unanimous=sum(u == 5 for u in all3.values()),
            )
        )
    save(ROOT / f"verification/consensus/{v}.npz", t=flat(q), **candidates)
    dump(ROOT / f"verification/consensus/{v}.json", data)
    return rows, ref, counts


def modelstats(rows):
    sums = []
    for key in dict.fromkeys((r["model"], r["display"]) for r in rows):
        rr = [
            {k: a for k, a in r.items() if k not in ("v", "display", "model")}
            for r in rows
            if (r["model"], r["display"]) == key
        ]
        assert len(rr) == 9
        b = aggregate(rr)
        for f in ("typed", "words"):
            b[f] = sum(x[f] for x in rr)
        sums.append(dict(model=key[0], display=key[1], **b))
    return sums


def report(out):
    rows = sum([a for a, b, c in out], [])
    ref = sum([b for a, b, c in out], [])
    counts = sum([c for a, b, c in out], [])
    sums = modelstats(rows)
    refer = []
    for key in dict.fromkeys(z["model"] for z in ref):
        refer.append(
            dict(
                model=key,
                **summary(
                    [
                        {k: a for k, a in r.items() if k not in ("v", "model")}
                        for r in ref
                        if r["model"] == key
                    ]
                ),
            )
        )
    avg = next(r for r in sums if r["model"] == "trees" and r["display"] == "three")
    base = next(
        x for x in read(ROOT / "tables/exposure/comparison.json")["means"] if x["method"] == "base"
    )
    ok = (
        avg["n3"] > base["n3"]
        and avg["recovered"] > base["recovered"]
        and avg["duplicate"] <= base["duplicate"] + 0.01
        and avg["typed"] >= 0.99 * base["typed"]
    )
    note = {k: int(sum(x[k] for x in counts)) for k in ("unanimous", "same_set", "all_unanimous")}
    dump(
        OUT / "result.json",
        dict(
            eligible=ok,
            definition=sha(ROOT / "consensus_plan.json"),
            records=sums,
            reference=refer,
            agreement=note,
        ),
        True,
    )
    for n, m in (
        ("per_episode", rows),
        ("reference", ref),
        ("overall", sums),
        ("chapters", counts),
    ):
        write_csv(OUT / (n + ".csv"), m)
    print(ok, note, "ref", round(refer[-1]["n3"], 4))
    for r in sums:
        print(
            r["model"],
            r["display"],
            *[round(r[f], 4) for f in ("n3", "recovered", "similar", "typed", "duplicate")],
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        out = list(pool.map(compare, VERS))
    report(out)
