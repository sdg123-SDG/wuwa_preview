"""Local alternatives on a frozen ranking, without reading any held-out human annotations."""

from base3 import *
from metrics3 import ham, h
from information3 import screen_words
from scipy.special import logit
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor

SPEC = read(ROOT / "shortlist_plan.json")
MEMBERS = read(ROOT / "chrono_second_plan.json")["groups"]
TARGETS = read(ROOT / "prospective_plan.json")["targets"]
DIR = ROOT / "shortlist"


def deny(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    file = str(args[0])
    if any(
        z in file
        for z in [
            "/data/datasets/",
            "/data/annotations/",
            "/data/experiments/",
            "/reference/",
            "/history/",
            "/tables/",
            "/verification/",
        ]
    ):
        raise RuntimeError(file)


def inputs(scope, v):
    if scope == "loeo":
        tr = split(v)[0]
        root = ROOT / f"consensus/inferred_trees/v{v}"
        q = read(root / "selections.json")
        with np.load(root / "scores.npz") as z:
            assert np.array_equal(z["t"], flat(q))
            s = z["trees"]
        top = [row["top"]["trees"] for row in q]
        brief = [row["seconds"] for row in read(ROOT / f"enhanced/v{v}/chapters.json")]
        phi = None
    else:
        tr = VERS[: VERS.index(v) - 1]
        root = ROOT / "chrono" / v
        q = read(root / "operational/candidates.json")
        with np.load(root / "operational/predictions.npz") as z:
            assert np.array_equal(z["t"], flat(q))
            s = z["ensemble_both"]
        top = read(root / "operational/decisions.json")["ensemble_both_top"]
        brief = read(root / "optimized/solutions.json")["ensemble.original.quality_text"]
        phi = ROOT / "chrono/roles" / fitname(tr) / (v + ".npz")
    assert sum(map(len, brief)) == len(q) * 2 and all(
        x == y[: len(x)] for x, y in zip(brief, top, strict=True)
    )
    prob = {}
    for tag in MEMBERS:
        if scope == "loeo":
            path = ROOT / "rerank" if tag == "original" else ROOT / "rerank_repeats" / tag
            with np.load(path / "second" / v / "auto.npz") as z:
                assert np.array_equal(z["t"], flat(q)) and tuple(z["train"]) == tr
                prob[tag] = np.where(z["index"] < 6, z["mix_6"], z["mix_99"])
        else:
            with np.load(root / "optimized" / (tag + ".npz")) as z:
                assert np.array_equal(z["t"], flat(q))
                prob[tag] = z["p"]
    prob["mean"] = np.mean(list(prob.values()), 0)
    return q, s, dict(full=top, brief=brief), prob, screen_words(v, tr, profile_path=phi)


def zscore(x):
    return (x - x.mean()) / max(1.0e-5, x.std())


def refine(v, r, orig, s, p, hh, active):
    raw = zscore(s)
    y = 0.65 * raw + 0.35 * zscore(logit(np.clip(p, 0.01, 0.99)))
    t = r["t"]
    idx = [t.index(x) for x in orig]

    def tokens(a):
        return set().union(*(active[t[j]] for j in a))

    def counts(items):
        a = np.array([t[i] for i in items])
        ij = np.triu_indices(len(a), 1)
        h0 = ham(hh[a])[ij]
        gap = np.abs(a[:, None] - a[None, :])[ij]
        return np.array([(h0 < 7).sum(), (h0 < 12).sum(), ((gap <= 3) & (h0 < 10)).sum()])

    words = tokens(idx)
    limit = counts(idx)
    admit = idx
    best = 0.0
    for j in range(1, len(idx)):
        for i in np.argsort(-s, kind="stable")[:6]:
            if i in idx or raw[i] < raw[idx[j]] - 0.5:
                continue
            gain = p[i] - p[idx[j]]
            if gain <= best:
                continue
            new = idx.copy()
            new[j] = int(i)
            if not words.issubset(tokens(new)) or np.any(counts(new) > limit):
                continue
            admit = new
            best = gain

    def sort0(ids, key):
        return [t[j] for j in sorted(ids, key=lambda i: -key[i])]

    out = dict(
        raw=orig,
        probability=sort0(idx, p),
        order=sort0(idx, y),
        one_swap=[t[k] for k in admit],
        swap_order=sort0(admit, y),
    )
    assert list(out) == SPEC["arms"] and out["one_swap"][0] == orig[0]
    assert all(len(a) == len(set(a)) == len(orig) for a in out.values())
    assert set(out["order"]) == set(out["probability"]) == set(orig) and set(
        out["swap_order"]
    ) == set(out["one_swap"])
    return out


def job(work):
    scope, v = work
    sys.addaudithook(deny)
    with threadpool_limits(limits=1):
        q, s, base, prob, (_, typed, imp) = inputs(scope, v)
        hh = h(v)
        active = [
            {
                (w, c)
                for w, c in value
                if len(w) > 1
                and imp[i].get(w, 0.0) >= 0.35
                and CLASSES[c] not in ("版本名", "无信息")
            }
            for i, value in enumerate(typed)
        ]
        result = defaultdict(list)
        for tag, p in prob.items():
            for budget, lists in base.items():
                for (r, j), orig in zip(slices(q), lists, strict=True):
                    for name, m in refine(v, r, orig, s[j], p[j], hh, active).items():
                        result[f"{tag}.{budget}.{name}"].append(m)
        assert len(result) == 60 and all(len(rows) == len(q) for rows in result.values())
        dump(
            DIR / scope / (v + ".json"),
            dict(plan=sha(ROOT / "shortlist_plan.json"), predictions=result),
        )
    print(scope, v, len(q), flush=True)


def jobs():
    return [(k, v) for k, vs in [("loeo", VERS), ("chrono", TARGETS)] for v in vs]


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as pool:
        list(pool.map(job, jobs()))
