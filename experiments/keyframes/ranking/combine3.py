"""Helpers for score-only evaluation. Never load frame labels to generate a ranking."""

from datasets3 import *
from metrics3 import order, summary, evaluate, historder


def query(test, part):
    val = split(test)[1]
    if part == "val":
        return test_labs(val, True)
    return layout(test, "ref" if part == "test" else part)


def loadscore(test, name, part="test", family="first"):
    if "/" in name:
        family, name = name.split("/", 1)
    path = dest(family, name, test)
    with np.load(path) as z:
        tr, val = split(test)
        assert str(z["held"]) == test and str(z["valid"]) == val and tuple(z["train"]) == tr
        assert np.array_equal(z[part + "_t"], flat(query(test, part)))
        return z[part].astype("f8")


def pergroup(q, x, kind="z"):
    y = np.zeros_like(x, dtype="f8")
    for r, j in slices(q):
        a = x[j]
        if kind == "z":
            y[j] = (a - a.mean()) / max(1e-5, a.std())
        elif kind == "raw":
            y[j] = a
        elif kind == "soft":
            p = np.exp(a - a.max())
            y[j] = p / p.sum()
        elif kind == "ranks":
            from scipy.stats import rankdata

            y[j] = 1 / np.sqrt(rankdata(-a))
        elif kind == "center":
            y[j] = a - a.mean()
        else:
            raise KeyError(kind)
    return y


def blend(test, names, part="test", weights=None, kind="z"):
    q = query(test, part)
    return np.average(
        [pergroup(q, loadscore(test, m, part), kind) for m in names], axis=0, weights=weights
    )


def write_blend(fam, tag, names, weights=None, kind="z", modes=("val", "test", "auto")):
    for v in VERS:
        tr, val = split(v)
        info = {}
        for which in modes:
            info[which] = blend(v, names, which, weights, kind).astype("f4")
            info[which + "_t"] = flat(query(v, which))
        save(dest(fam, tag, v), held=v, train=tr, valid=val, **info)
        dump(
            dest(fam, tag, v).with_suffix(".json"), dict(members=names, kind=kind, weights=weights)
        )


def metrics_for(name, v, mode="test", clean=False, breakdown=False):
    if name.startswith("old"):
        assert mode == "test"
        ids = historder(v, name.split(":")[-1])
    else:
        q = query(v, mode)
        s = loadscore(v, name, mode)
        ids = order(q, s)
    vv = split(v)[1] if mode == "val" else v
    return evaluate(vv, ids, clean or mode == "val", breakdown)


def results(names, tag):
    out = {}
    aggregates = []
    per = []
    details = []
    for name in names:
        scores = [metrics_for(name, v) for v in VERS]
        for v, s in zip(VERS, scores):
            per.append(dict(model=name, v=v, **s))
            details.extend(dict(model=name, **row) for row in metrics_for(name, v, breakdown=True))
        b = [metrics_for(name, v, clean=True)["n3"] for v in VERS]
        out[name] = dict(**summary(scores), clean=avg_score(b))
        aggregates.append(dict(model=name, **out[name]))
    path = ROOT / "tables" / tag
    for nm, d in (("by_episode", per), ("overall", aggregates), ("queries", details)):
        write_csv(path / (nm + ".csv"), d)
    dump(path / "summary.json", out, True)
    print("n3    p1    p3    rec   hit   distinct")
    for m, d in out.items():
        print(" ".join(f"{d[k]:.3f}" for k in ("n3", "p1", "p3", "r3", "hit", "distinct")), m)
    return out


def avg_score(a):
    return float(np.mean(a))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="first")
    p.add_argument("--first", action="store_true")
    p.add_argument("models", nargs="*")
    a = p.parse_args()
    if a.first:
        spec = read(ROOT / "first_plan.json")
        assert spec["protocol"] == sha(ROOT / "protocol.md")
        write_blend("first", "fixed", spec["members"])
    names = ["old:orig"] + (
        a.models
        or sorted(
            x.name for x in (ROOT / "scores/first").iterdir() if len(list(x.glob("*.npz"))) == 9
        )
    )
    results(names, a.tag)
