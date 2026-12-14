"""Joint alignment and classification evaluation on explicit reviewed blocks only."""

from common import *
from block_model import aligned, apply_links, C


def table(y, p):
    assert len(y) == len(p) and (y >= 0).all() and (p >= -1).all()
    return np.bincount((C + 1) * y + p + 1, minlength=C * (C + 1)).reshape(C, C + 1)


def f1(cm):
    den = cm.sum(1) + cm[:, 1:].sum(0)
    return 2 * np.diag(cm[:, 1:]) / np.maximum(den, 1)


def macro(y, p):
    mat = table(y, p)
    return float(f1(mat)[mat.sum(1) > 0].mean()) if len(y) else 0.0


def summary(g, p, mask=None):
    folds = {}
    exp = g["src"] != "bulk"
    if mask is not None:
        exp &= mask
    for v in VERS:
        i = (g["v"] == v) & exp
        y = g["label"][i]
        pred = p[i]
        hit = pred >= 0
        folds[v] = dict(
            n=int(i.sum()),
            matched=int(hit.sum()),
            correct=int((y == pred).sum()),
            end=macro(y, pred),
            conditional=macro(y[hit], pred[hit]),
        )
    y = g["label"][exp]
    pred = p[exp]
    cm = table(y, pred)
    ct = cm.copy()
    ct[:, 0] = 0
    per = {
        c: dict(
            n=int(cm[j].sum()),
            matched=int(ct[j].sum()),
            correct=int(cm[j, j + 1]),
            pred=int(cm[:, j + 1].sum()),
            end=float(f1(cm)[j]),
            conditional=float(f1(ct)[j]),
        )
        for j, c in enumerate(CLASSES)
    }
    return dict(
        n=len(y),
        matched=int((pred >= 0).sum()),
        correct=int((y == pred).sum()),
        end=float(np.mean([r["end"] for r in folds.values()])),
        conditional=float(np.mean([r["conditional"] for r in folds.values()])),
        pooled=float(f1(cm).mean()),
        classes=per,
        folds=folds,
        matrix=cm.tolist(),
    )


def old_predictions(g):
    ys = read(OLD / "refine/heldout_predictions.json")
    out = {}
    for method in ("960_static", "1280_static", "1280_time"):
        dic = {r["id"]: r for r in ys[method]}
        p = np.full(len(g["v"]), -1, "i2")
        for i in np.flatnonzero(g["src"] != "bulk"):
            row = dic[g["ident"][i]]
            assert row["episode"] == g["v"][i] and row["truth"] == CLASSES[g["label"][i]]
            if row["pred"] is not None:
                p[i] = CLASSES.index(row["pred"])
        out["old_" + method] = p
    return out


def delta(g, old, new):
    ok = (old >= 0) & (new >= 0) & (g["src"] != "bulk")

    def dif(a, b, k):
        return paired([b["folds"][v][k] - a["folds"][v][k] for v in VERS])

    a, b = [summary(g, p) for p in (old, new)]
    c, d = [summary(g, p, ok) for p in (old, new)]
    return dict(
        end=dif(a, b, "end"),
        conditional=dif(a, b, "conditional"),
        common_n=int(ok.sum()),
        common=dif(c, d, "end"),
        common_a=c["end"],
        common_b=d["end"],
        correct_lost=int(((old == g["label"]) & (new != g["label"]) & ok).sum()),
        correct_gained=int(((old != g["label"]) & (new == g["label"]) & ok).sum()),
    )


def collect(folder, mode, allowed=None, include_links=True, feature_mode=None):
    g = gold()
    d = aligned(feature_mode or mode)
    out = {}
    choices = {}
    for test in VERS:
        file = ROOT / folder / mode / (test + ".npz")
        tr, val = split(test)
        a = dict(np.load(file))
        q = a.pop("q")
        assert tuple(a.pop("train")) == tr and a.pop("val").item() == val
        assert set(d["v"][q]) == {test, val}
        fields = {}
        scores = {}
        for method, p in a.items():
            assert p.shape == (len(q), C) and np.isfinite(p).all()
            for tag, r in (("", 0.0), ("+", 0.8)) if include_links else (("", 0.0),):
                key = method + tag
                pred = np.full(len(g["v"]), -1, "i2")
                pred[d["ix"][q]] = apply_links(p, d["links"][q], r).argmax(1)
                ix = (g["v"] == val) & (g["src"] != "bulk")
                fields[key] = pred
                if allowed is None or key in allowed:
                    scores[key] = macro(g["label"][ix], pred[ix])
        win = max(scores, key=scores.get)
        choices[test] = dict(valid=val, winner=win, scores=scores)
        fields["validation"] = fields[win]
        for m, p in fields.items():
            selected = (g["v"] == test) & (g["src"] != "bulk")
            out.setdefault(m, np.full(len(g["v"]), -1, "i2"))[selected] = p[selected]
    return out, choices


def report(folder, mode, allowed=None):
    g = gold()
    raw, choices = collect(folder, mode, allowed)
    preds = {**old_predictions(g), **raw}
    summaries = {key: summary(g, p) for key, p in preds.items()}
    default = preds["old_960_static"]
    drawing = ROOT / folder / mode
    dump(drawing / "scores.json", summaries)
    dump(drawing / "valid.json", choices)
    save(drawing / "heldout.npz", ident=g["ident"], **preds)
    assert abs(summaries["old_960_static"]["end"] - 0.4288) < 1e-4
    ranked = sorted(summaries, key=lambda x: -summaries[x]["end"])
    print(mode)
    for k in dict.fromkeys(["old_960_static", "validation", *ranked[:10]]):
        z = summaries[k]
        print(
            k, round(z["end"], 4), round(z["conditional"], 4), z["correct"], round(z["pooled"], 4)
        )
    dump(drawing / "deltas.json", {k: delta(g, default, p) for k, p in preds.items()})


if __name__ == "__main__":
    for m in sys.argv[2:]:
        report(sys.argv[1], m)
