"""Read only the frozen temporal predictions for scoring. Always count unmatched reference chapters."""

from chron_roles3 import *
from deployed3 import evaluate_auto, aggregate, match_intervals, credit
from episode_score import cutscore, topic_score
from collections import defaultdict


def one(v, q, sel):
    m = evaluate_auto(v, q, sel)
    pairs = match_intervals(q, refs(v))
    pos = test_labs(v)
    ok = [
        (r, pairs[r["j"]][0])
        for r in pos
        if r["j"] in pairs and r["topic"] == q[pairs[r["j"]][0]]["topic"]
    ]
    m.update(topic_matched=len(ok), n3_topic=sum(credit(r, sel[j])["n3"] for r, j in ok) / len(pos))
    return m


def one_episode(te):
    path = WORK / te
    rank = path / "ranking"
    out = read(rank / "selected.json")
    assert len(out) == 20
    with np.load(path / "episodes.npz") as z:
        cut = cutscore(te, z["cuts"])
        metric = topic_score(te, z["topic"])
    product = dict(
        v=te, chapter=len(read(path / "chapters.json")), ref=len(refs(te)), **metric, **cut
    )
    rows = []
    for key, s in out.items():
        fit, schedule, model = key.split("_")
        q = read(rank / (schedule + ".json"))
        assert len(q) == product["chapter"]
        for n in (2, 3):
            c = one(te, q, [t[:n] for t in s])
            rows.append(dict(v=te, train=fit, schedule=schedule, model=model, limit=n, **c))
    return product, rows


def report():
    with ProcessPoolExecutor(5) as pool:
        combined = list(pool.map(one_episode, PLAN["targets"]))
    cuts = [r for r, _ in combined]
    rows = [a for _, z in combined for a in z]
    tree = defaultdict(list)
    for a in rows:
        tree[(a["train"], a["schedule"], a["model"], a["limit"])].append(
            {k: x for k, x in a.items() if k not in ("v", "train", "schedule", "model", "limit")}
        )
    stats = []
    for (fit, sched, model, n), rr in tree.items():
        assert len(rr) == 5
        combined0 = aggregate(rr)
        combined0["topic_matched"] = sum(r["topic_matched"] for r in rr)
        stats.append(dict(train=fit, schedule=sched, model=model, limit=n, **combined0))
        if n == 3:
            print(
                fit,
                sched,
                model,
                f"{combined0['n3']:.4f}",
                combined0["recovered"],
                combined0["similar"],
                combined0["proposed"],
            )

    def get(train="refit", schedule="five", model="combined", limit=3):
        return [
            d
            for d in rows
            if (d["train"], d["schedule"], d["model"], d["limit"])
            == (train, schedule, model, limit)
        ]

    changes = {}
    for name, base in [
        ("vs_text", get(model="text")),
        ("vs_tree", get(model="care")),
        ("vs_single", get(schedule="one")),
        ("vs_early", get(train="before")),
    ]:
        changes[name] = {
            k: paired([a[k] - b[k] for a, b in zip(get(), base, strict=True)])
            for k in ("n3", "p1", "n3_topic", "recovered", "similar")
        }
    upstream = dict(
        episodes=cuts,
        chapters=sum(z["chapter"] for z in cuts),
        refs=sum(z["ref"] for z in cuts),
        h10=sum(z["H10"] for z in cuts),
        nsame=sum(z["nsame"] for z in cuts),
        macro={k: float(np.mean([z[k] for z in cuts])) for k in ("F", "F5", "F10", "S10")},
    )
    path = ROOT / "tables/chronological"
    write_csv(path / "per_episode.csv", rows)
    write_csv(path / "segmentation.csv", cuts)
    write_csv(path / "mean.csv", stats)
    dump(path / "report.json", dict(upstream=upstream, results=stats, changes=changes), True)
    print(upstream["macro"], changes["vs_text"]["n3"])


if __name__ == "__main__":
    report()
