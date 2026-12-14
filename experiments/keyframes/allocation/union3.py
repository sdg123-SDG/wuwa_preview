"""Sensitivity to the timestamp of the first sampled frame. Do not alter automatic chapter boundaries."""

from deployed3 import *
from argparse import ArgumentParser

A = "auto"
T = "phase10"
F = "phase5"
R = "shift3"
L = "shift-3"
S = "steady"
VARIANTS = {
    "original": ([A], 0.0),
    "snap10": ([T], 0.0),
    "snap5": ([F], 0.0),
    "steady": ([S], 0.0),
    "plus10": ([A, T], 0.0),
    "plus10_pen": ([A, T], 0.5),
    "plusSteady": ([A, S], 0.4),
    "phase": ([A, F, T], 0.5),
    "offset": ([A, L, R], 0.5),
    "all": ([A, F, T, L, R, S], 0.6),
    "backed": ([A, F, T, L, R, S], 1.2),
}


@lru_cache(maxsize=200)
def aligned(v, mode, model):
    with np.load(ROOT / "pred" / mode / model / (v + ".npz")) as z:
        assert str(z["v"]) == v and str(z["mode"]) == mode
        q = layout(v, mode)
        assert np.array_equal(z["t"], flat(q))
        scores = z["y"]
    y = pergroup(q, scores.astype("f8"))
    return [(r, y[j], scores[j]) for r, j in slices(q)]


def merge(v, model, modes, penalty):
    x = [aligned(v, m, model) for m in modes]
    q = []
    arr = []
    for spec in zip(*x):
        r = spec[0][0]
        assert all((s["start"], s["end"]) == (r["start"], r["end"]) for s, a, b in spec)
        if len(spec) == 1:
            q.append(r)
            arr.extend(spec[0][2].tolist())
            continue
        d = defaultdict(list)
        u = {}
        for chapter, y, _ in spec:
            for t, p, b in zip(chapter["t"], y, chapter["cut"]):
                d[t].append(p)
                u[t] = b
        tt = sorted(d)
        values = [np.mean(d[t]) - penalty * (1 - len(d[t]) / len(modes)) for t in tt]
        arr.extend(values)
        q.append(dict(r, t=tt, cut=[u[t] for t in tt]))
    return q, np.asarray(arr)


def run(model):
    rows = []
    eps = []
    for name, (modes, penalty) in VARIANTS.items():
        parts = []
        for v in VERS:
            q, y = merge(v, model, modes, penalty)
            chosen = top(q, order(q, y))
            scores = evaluate_auto(v, q, chosen)
            parts.append(scores)
            eps.append(dict(variant=name, v=v, **scores))
        a = aggregate(parts)
        rows.append(dict(variant=name, **a))
        print(
            name,
            a["candidates"],
            a["reachable"],
            a["budget"],
            a["recovered"],
            a["similar"],
            round(a["n3"], 4),
            round(a["distinct"], 3),
        )
    output = ROOT / "tables" / "sampling" / model
    write_csv(output / "overall.csv", rows)
    write_csv(output / "episodes.csv", eps)
    dump(output / "results.json", rows, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("model", nargs="?", default="fixed")
    run(p.parse_args().model)
