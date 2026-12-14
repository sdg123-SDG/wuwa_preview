"""Ranking metrics independent of training. Verify against frozen historical per-episode files."""

from base3 import *
from pixels3 import ph
from math import log2

disc = np.array([1 / log2(i + 2) for i in range(3)])


@lru_cache(maxsize=12)
def h(v):
    return ph(v)


def hdist(a, b):
    return np.bitwise_count(np.bitwise_xor(a, b))


def ham(hh):
    return hdist(hh[:, None], hh[None, :])


def avg(seq):
    return float(np.mean(seq)) if len(seq) > 0 else None


def summary(rows):
    return {k: avg([row[k] for row in rows if row[k] != None]) for k in rows[0]}


def gains(g, binary=False):
    return (np.asarray(g) > 0).astype(int) if binary else 2 ** np.asarray(g, dtype=int) - 1


def ndcg3(g, t, binary=False):
    a = gains(g, binary)
    denom = disc[: len(a)] @ np.sort(a)[::-1][:3]
    return float((disc[: len(t)] @ a[t]) / denom) if denom > 0 else 0.0


def div_features(v, t):
    t = np.array(t, int)
    d = ham(h(v)[t])
    i, j = np.triu_indices(len(t), 1)
    kept = []
    for k in range(len(t)):
        if all(d[k, j] >= 12 for j in kept):
            kept.append(k)
    return dict(
        distinct=len(kept),
        div=avg(d[i, j] / 64.0),
        gap=avg(abs(t[i] - t[j])),
        dup=avg(d[i, j] < 12),
        near=avg(d[i, j] < 7),
        anydup=int(len(kept) < len(t)) if len(t) > 1 else None,
    )


def metrics(r, sel):
    t = np.asarray(r["t"])
    g = np.asarray(r["g"])
    assert np.max(g) > 0 and 0 < len(sel) == min(3, len(g)) and len(set(sel)) == len(sel)
    ix = np.asarray(sel, dtype=int)
    tp = int(sum(g[ix] > 0))
    n = int(sum(g > 0))
    return dict(
        n3=ndcg3(g, ix),
        p1=int(g[ix[0]] > 0),
        p3=tp / len(ix),
        r3=tp / n,
        hit=int(tp > 0),
        b3=ndcg3(g, ix, True),
        ceiling=min(1.0, 3 / n),
        **div_features(r["v"], t[ix]),
    )


def evaluate(v, orders, clean=False, breakdown=False):
    rows = []
    meta = []
    for r in test_labs(v, clean):
        s = orders[r["j"]]
        x = metrics(r, s)
        rows.append(x)
        meta.append(
            dict(
                v=v,
                j=r["j"],
                topic=r["topic"],
                start=r["start"],
                n=len(r["t"]),
                labels=sum(g > 0 for g in r["g"]),
                picks=" ".join(str(r["t"][i]) for i in s),
                **x,
            )
        )
    return meta if breakdown else summary(rows)


def order(q, scores):
    assert len(flat(q)) == len(scores) and np.isfinite(scores).all()
    return {r["j"]: np.argsort(-scores[k], kind="stable")[:3].tolist() for r, k in slices(q)}


def historder(v, name="orig"):
    f = read(ROOT / "history" / (v + ".json"))
    return {r["j"]: f[mt(v, r["start"])]["order"][name] for r in test_labs(v)}


def sanity():
    old = []
    by = {}
    for v in VERS:
        ids = historder(v)
        num = evaluate(v, ids)
        rr = next(
            q
            for q in readcsv(FROZEN / "mmr/outer_per_video.csv")
            if q["video"] == "v" + v and q["model"] == "lambdarank" and q["method"] == "orig"
        )
        for key, ori in zip(
            ("n3", "p3", "r3", "distinct", "div", "gap"),
            ("ndcg@3", "p@3", "recall@3", "distinct@3", "phash_div@3", "time_spread@3"),
        ):
            assert abs(float(rr[ori]) - num[key]) < 1e-10, (key, rr[ori], num[key])
        old.append(dict(v=v, **num))
        by[v] = num
    write_csv(ROOT / "audit/frozen.csv", old)
    dump(
        ROOT / "audit/history.json",
        dict(summary=summary(list(by.values())), episodes=by, protocol=sha(ROOT / "protocol.md")),
        True,
    )
    print(summary(list(by.values())))
    print("per budget", sum(min(3, sum(g > 0 for g in r["g"])) for v in VERS for r in test_labs(v)))


if __name__ == "__main__":
    sanity()
