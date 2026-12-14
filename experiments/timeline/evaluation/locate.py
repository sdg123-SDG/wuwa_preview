"""Locked test comparisons of position-only refinement and optional reranking."""

import strict_replay
from episode_score import *
from order import infer, learn
from microcut import project, DEST
from joint import aux, support
from verify_final import stricter, avg
import argparse

SRC = Path("isolated_counts/three/valid")


def constrained(score, origin, radius=6, gap=12, penalty=0.12):
    k = len(origin)
    T = len(score)
    if k == 0:
        return np.zeros(0, int)
    delta = np.arange(-radius, radius + 1)
    grid = origin[:, None] + delta[None, :]
    m = score[np.clip(grid, 0, T - 1)]
    m = m / (0.06 + m.max(1, keepdims=True)) - penalty * (delta[None, :] / radius) ** 2
    m[(grid <= 0) | (grid >= T)] = -1.0e10
    valid = grid[1:, :, None] - grid[:-1, None, :] >= gap
    back = np.zeros_like(grid)
    for i in range(1, k):
        p = np.where(valid[i - 1], m[i - 1][None, :], -1.0e10)
        back[i] = p.argmax(1)
        m[i] += p.max(1)
    sel = []
    j = m[-1].argmax()
    for i in range(k - 1, -1, -1):
        sel.append(grid[i, j])
        j = back[i, j]
    out = np.array(sel[::-1])
    assert (
        np.all(abs(out - origin) <= radius)
        and (np.diff(out) >= gap).all()
        and out[0] > 0
        and out[-1] < T
    )
    return out


def adjust(orig, base, ev):
    center, wide, short, long = ev.T

    # Preserve score units across streams using a robust scale, independent of the target annotation.
    def unit(x):
        return x / max(0.025, np.quantile(x, 0.975))

    raw = unit(base)
    head = unit(center)
    w = unit(wide)
    close = unit(short)
    mix = 0.45 * raw + 0.35 * head + 0.20 * close
    return dict(
        unchanged=orig,
        tree=constrained(raw, orig),
        offset=constrained(head, orig),
        within=constrained(close, orig),
        blend=constrained(mix, orig),
        soft=constrained(0.65 * raw + 0.35 * close, orig, penalty=0.24),
        shift=constrained(0.5 * w + 0.5 * head, orig, penalty=0.25),
        rerank_light=equal_cuts(0.75 * raw + 0.18 * head + 0.07 * close, len(orig)),
        rerank_mixed=equal_cuts(mix, len(orig)),
        rerank_offset=equal_cuts(0.35 * raw + 0.65 * head, len(orig)),
        rerank_cnn=equal_cuts(0.45 * head + 0.30 * close + 0.25 * w, len(orig)),
    )


def getev(v, r, valid):
    key = "valid_p" if valid else "p"
    arr = [project(np.load(DEST / f"seed{i}" / v / "scores.npz")[key]) for i in r]
    return np.mean(arr, axis=0)


def evaluate_run(reps, name):
    path = DEST / name
    rows = {}
    check = {}
    strict = {}
    orig = read(ROOT / "order" / SRC / "scores.json")["validation"]["folds"]
    for v in VERS:
        tr, val = split(v)
        root = ROOT / "joint" / SRC / v
        z = dict(np.load(root / "scores.npz"))
        a = read(root / "out.json")
        valid = support(z["valid_p"], aux("isolated_counts", a["streams"], v, True), a["key"][0])[0]
        va = adjust(z["valid_cuts"], valid, getev(v, reps, True))
        test = getev(v, reps, False)
        na = adjust(z["natural"], z["score"], test)
        eq = adjust(z["equal"], z["score"], test)
        vals = {k: cutscore(val, va[k])["F5"] for k in va}
        sel = {}
        for key in ("local", "global"):
            allowed = [
                k for k in vals if (k == "unchanged" or k.startswith("rerank") == (key == "global"))
            ]
            choice = max(allowed, key=vals.get)
            sel[key] = choice
            for d in (va, na, eq):
                d[key] = d[choice]
        order = read(ROOT / "order" / SRC / v / "decoder.json")
        assert order["val"] == val and tuple(order["train"]) == tr and a["val"] == val
        dec = order["winner"]
        prior = learn(tr)
        check[v] = dict(validation=val, train=tr, scores=vals, selected=sel, decoder=dec)
        arrays = {}
        for k in na:
            p = infer(z["p"], na[k], prior, dec)
            e = infer(z["p"], eq[k], prior, dec)
            m = dict(
                topic=topic_score(v, p),
                topic_equal=topic_score(v, e),
                natural=cutscore(v, na[k]),
                equal=cutscore(v, eq[k]),
            )
            assert len(na[k]) == len(z["natural"]) and len(eq[k]) == BUDGET[v]
            rows.setdefault(k, {})[v] = m
            if k == "unchanged":
                assert all(m[g] == orig[v][g] for g in m)
            strict.setdefault(k, {})[v] = stricter(*annotations(v), eq[k], e)
            for suffix, t in zip(
                ("topic", "topic_equal", "natural", "equal", "valid"), (p, e, na[k], eq[k], va[k])
            ):
                arrays[k + "_" + suffix] = t
        save(path / (v + ".npz"), **arrays)
    res = {}
    for k, row in rows.items():
        m = aggregate(row)
        res[k] = dict(metrics=m, folds=row, vs_main=compare(row, orig), strict=avg(strict[k]))
        if name == "three" or k in ("local", "global", "blend", "rerank_light"):
            print(
                name,
                k,
                *[
                    round(m[w][q], 4)
                    for w, q in (
                        ("topic", "F"),
                        ("natural", "F5"),
                        ("equal", "F5"),
                        ("equal", "F10"),
                        ("equal", "H5"),
                        ("equal", "H10"),
                    )
                ],
                res[k]["strict"]["both"],
            )
    dump(path / "scores.json", res, True)
    dump(path / "selection.json", check, True)


if __name__ == "__main__":
    for r in range(3):
        evaluate_run([r], "run" + str(r))
    evaluate_run([0, 1, 2], "three")
