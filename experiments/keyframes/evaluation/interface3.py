"""Optional non-destructive boundary alignment at the E2 -> E3 interface. The original automatic intervals stay available."""

from deploy_consensus3 import all_groups, OUT
from deploy_only3 import *
from brief3 import allocate
from information3 import screen_words

BASE = ROOT / "interface"
MODES = ("native", "five", "ten", "same_five")


def construct(v, original, h, mode, spec):
    n = len(h)
    a = [0]
    for prev, c in zip(original, original[1:]):
        grid = {
            "native": 1,
            "five": 5,
            "ten": 10,
            "same_five": 5 if c["topic_id"] == prev["topic_id"] else 1,
        }[mode]
        p = ((c["start"] + grid // 2) // grid) * grid
        a.append(p)
    bounds = a + [n]
    assert min(np.diff(bounds)) >= 1 and len(bounds) == len(original) + 1
    hh = {i: f"{int(x):016x}" for i, x in enumerate(h)}
    batches = defaultdict(list)
    q = []
    for i, (s, e) in enumerate(zip(bounds, bounds[1:])):
        r, stats, raw = union(hh, n, v, i, s, e)
        q.append(r)
        for name in spec["schedules"]:
            seq = schedule(hh, n, s, e, name) or list(zip(raw["t"], raw["cut"]))
            batches[name].append(dict(raw, t=[t for t, k in seq], cut=[k for t, k in seq]))
    return q, batches


def one(v):
    opts("cpu")
    tr, val = split(v)
    path = OUT / f"weights/{v}"
    log = allow_inputs()
    spec = read(path / "model.json")
    assert tuple(spec["train"]) == tr and spec["validation"] == val
    for f, digest in spec["files"].items():
        assert sha(path / f) == digest
    orig = read(UP / f"deliver/v{v}/chapters.json")
    st = time.monotonic()
    h = ph(v)
    with threadpool_limits(limits=1):
        sig = dict(np.load(ROOT / f"signals/{v}.npz"))
        _, _, a, b = content(v)
        imp = screen_words(v, tr)[2]
        for mode in MODES:
            q, batches = construct(v, orig, h, mode, spec)
            preds, advice, ns, votes = all_groups(v, batches, q, spec, path, sig, (a, b))
            y = preds.mean(0)
            ids = robust_orders(v, q, y, spec["mmr"], spec["min_gap"])
            triples = []
            for i, (r, c) in enumerate(zip(q, orig)):
                p = [r["t"][k] for k in ids[i]]
                triples.append(p)
                r.update(
                    topic=c["topic"],
                    topic_id=c["topic_id"],
                    source_start=c["start"],
                    source_end=c["end_exclusive"],
                    screen_score=float(advice["mix"][i]),
                    count_scores=advice["count"][i].tolist(),
                    top=p,
                )
            brief = allocate(v, q, y, triples, "priority_text", imp=imp)
            for r, k in zip(q, brief):
                r["brief"] = k
            save(
                BASE / mode / f"{v}.npz", t=flat(q), s=y, groups=preds, owner=v, train=tr, valid=val
            )
            dump(BASE / mode / f"{v}.json", q)
            print(mode, v, len(y), round(time.monotonic() - st, 2), flush=True)
    dump(
        BASE / f"logs/{v}.json",
        dict(
            test=v,
            valid=val,
            train=tr,
            source=sha(UP / f"deliver/v{v}/chapters.json"),
            inputs=sorted(log),
            config=sha(ROOT / "interface_plan.json"),
        ),
    )


def assessmode(v, mode):
    from deployed3 import evaluate_auto
    from evidence3 import keys, measure
    from episode_score import cutscore, topic_score

    q = read(BASE / mode / f"{v}.json")
    if mode == "native":
        stored = read(OUT / f"v{v}/chapters.json")
        assert all(
            x["brief"] == r["seconds"] and x["top"] == [a["second"] for a in r["images"]]
            for x, r in zip(q, stored, strict=True)
        )
    pred = np.concatenate([np.repeat(r["topic_id"], r["end"] - r["start"]) for r in q])
    b = [r["start"] for r in q[1:]]
    rcut = cutscore(v, b)
    topic = topic_score(v, pred)
    if mode == "native":
        with np.load(UP / f"deliver/v{v}/seconds.npz") as z:
            assert np.array_equal(pred, z["topic"]) and np.array_equal(b, z["cuts"])
    ref = keys(v)
    raw, typed, imp = screen_words(v, split(v)[0])
    a = []
    moved = [abs(r["start"] - r["source_start"]) for r in q]
    for f in ("top", "brief"):
        pictures = [r[f] for r in q]
        stats = evaluate_auto(v, q, pictures)
        m = measure(v, sum(pictures, []), ref, raw, typed)
        a.append(
            dict(
                mode=mode,
                display=f,
                v=v,
                **stats,
                **rcut,
                topic=topic["F"],
                active=topic["active"],
                typed=m["typed"],
                words=m["text"],
                changed=sum(t > 0 for t in moved),
                displaced=sum(moved),
            )
        )
    return a


def analyze():
    from deployed3 import aggregate

    rows = sum([assessmode(v, m) for m in MODES for v in VERS], [])
    stats = []
    diff = {}
    for m in MODES:
        for k in ("top", "brief"):
            g = [
                {f: y for f, y in r.items() if f not in ("mode", "display", "v")}
                for r in rows
                if r["mode"] == m and r["display"] == k
            ]
            x = aggregate(g)
            for f in (
                "n",
                "ntrue",
                "nsame",
                "H10",
                "H5",
                "changed",
                "displaced",
                "words",
                "typed",
                "tp10",
                "tp5",
            ):
                x[f] = sum(r[f] for r in g)
            stats.append(dict(mode=m, display=k, **x))
            print(
                m,
                k,
                *[
                    round(x[f], 4)
                    for f in (
                        "changed",
                        "topic",
                        "F5",
                        "F10",
                        "H10",
                        "rank_match",
                        "n3",
                        "recovered",
                        "similar",
                        "typed",
                    )
                ],
            )
            if m == "native":
                continue
            dif = {}
            for field in (
                "n3",
                "hit",
                "recovered",
                "similar",
                "typed",
                "topic",
                "F5",
                "F10",
                "H10",
            ):
                fetch = lambda a: np.array(
                    [r[field] for r in rows if r["mode"] == a and r["display"] == k]
                )
                dif[field] = paired(fetch(m) - fetch("native"))
            diff[m + "_" + k] = dif
    folder = ROOT / "tables/interface"
    write_csv(folder / "overall.csv", stats)
    write_csv(folder / "per_episode.csv", rows)
    dump(folder / "summary.json", dict(stats=stats, delta=diff), True)


if __name__ == "__main__":
    if "--eval" not in sys.argv:
        with ProcessPoolExecutor(9, max_tasks_per_child=1) as pool:
            list(pool.map(one, VERS))
    analyze()
