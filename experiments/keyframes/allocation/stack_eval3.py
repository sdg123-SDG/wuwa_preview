"""Exploratory impact of calibrated same-second probabilities on selection and allocation."""

from base3 import *
from deployed3 import *
from metrics3 import ham
from brief3 import inputs, allocate, priority
from evidence3 import keys, screen_words, measure
from stack_base3 import STACK
from scipy.special import logit, expit
from concurrent.futures import ProcessPoolExecutor
from heapq import heappush, heappop
from sklearn.metrics import brier_score_loss, roc_auc_score

OUT = ROOT / "tables/rerank"


def unit(x):
    return (x - x.mean()) / max(1e-5, x.std())


def refit_order(v, q, standard, ranks, prob, mix=0.35, freeze=True, all_candidates=False):
    result = []
    for r, j in slices(q):
        idx = np.arange(len(r["t"]))
        y = unit(standard[j])
        z = logit(np.clip(prob[j], 0.01, 0.99))
        a = unit(z)
        pick = np.ones(len(y), bool) if all_candidates else ranks[j] < 6
        y0 = y.copy()
        y[pick] = (1 - mix) * y[pick] + mix * a[pick]
        times = np.asarray(r["t"])
        dist = ham(h(v)[times])
        gap = np.abs(times[None, :] - times[:, None])
        kept = [int(np.argmax(y0))] if freeze else []
        for _ in range(3 - len(kept)):
            s = y.copy()
            if kept:
                dm = dist[:, kept].min(1)
                s -= 0.5 * np.maximum(0.0, 1 - dm.astype(float) / 19)
                bad = ((dist[:, kept] < 10) & (gap[:, kept] <= 3)).any(1)
                if (~bad).any():
                    s[bad] = -np.inf
                s[kept] = -np.inf
            kept.append(int(np.argmax(s)))
        result.append(times[kept].tolist())
    return result


def allocation(v, q, base, three, p, info, kind):
    heap = []
    curves = []
    output = []
    for (r, j), picks in zip(slices(q), three):
        t = r["t"]
        u = dict(zip(t, p[j]))
        a = dict(zip(t, base[j]))
        d = ham(h(v)[picks])
        x = []
        for k in (1, 2):
            old = priority(picks, t, a, r, k, "priority_text", info, d)
            prob = u[picks[k]]
            val = {
                "prob": prob,
                "guided": old * prob / expit(a[picks[k]]),
                "blend": old * np.sqrt(prob / expit(a[picks[k]])),
                "joint": prob
                * np.clip(r["screen_score"], 0.03, 0.97)
                * (0.35 + 0.65 * min(1, float(d[k, :k].min()) / 12)),
            }[kind]
            x.append(val)
        if x[1] > x[0]:
            x = [sum(x) / 2] * 2
        curves.append(x)
        heappush(heap, (-x[0], r["j"], 1))
        output.append(picks[:1])
    for _ in range(len(q)):
        _, i, k = heappop(heap)
        output[i].append(three[i][k])
        if k == 1:
            heappush(heap, (-curves[i][1], i, 2))
    assert sum(map(len, output)) == 2 * len(q)
    return output


def worker(v):
    q, y, standard = inputs(v, ROOT / "consensus")
    raw, typed, imp = screen_words(v, split(v)[0])
    labels = keys(v)
    pred = STACK / f"second/{v}"
    meta = read(pred / "meta.json")
    assert meta["test"] == v and tuple(meta["train"]) == split(v)[0]
    with np.load(pred / "auto.npz") as z:
        u = dict(z)
    assert np.array_equal(flat(q), u["t"]) and str(u["v"]) == v and tuple(u["train"]) == split(v)[0]
    a = u["mix_6"]
    full = u["mix_99"]
    p = np.where(u["index"] < 6, a, full)
    rr = lambda s=p, k=True, l=0.35, w=False: refit_order(v, q, y, u["index"], s, l, k, w)
    assert rr(l=0.0) == standard
    out = {
        "base": standard,
        "keep": rr(),
        "free": rr(k=False),
        "raw": rr(full, True, 0.35, True),
        "trust": rr(k=False, l=0.65),
    }
    for key in ("logistic", "extra_trees", "lightgbm"):
        out[key] = rr(np.where(u["index"] < 6, u[key + "_6"], u[key + "_99"]))
    for name, top0 in list(out.items()):
        if name not in ("base", "keep", "free"):
            continue
        out[name + "_brief"] = allocate(v, q, y, top0, "priority_text", imp=imp)
        for method in ("prob", "guided", "blend", "joint"):
            out[name + "_" + method] = allocation(v, q, y, top0, p, imp, method)
    result = []
    for name, t in out.items():
        perf = evaluate_auto(v, q, t)
        iv = measure(v, sum(t, []), labels, raw, typed)
        result.append(
            dict(
                v=v,
                method=name,
                **perf,
                typed=iv["typed"],
                words=iv["text"],
                changed=sum(int(b[0] != c[0]) for b, c in zip(t, standard)),
                ones=sum(len(x) == 1 for x in t),
            )
        )
    dump(OUT / f"out/{v}.json", out)
    return result


def run():
    with ProcessPoolExecutor(9) as pool:
        res = sum(list(pool.map(worker, VERS)), [])
    tab = []
    changes = {}
    for name in dict.fromkeys(s["method"] for s in res):
        row = [
            {k: v for k, v in s.items() if k not in ("v", "method")}
            for s in res
            if s["method"] == name
        ]
        a = aggregate(row)
        for k in ("typed", "words", "changed", "ones"):
            a[k] = sum(r[k] for r in row)
        tab.append(dict(method=name, **a))
        base = "base" if a["proposed"] == 1521 else "base_brief"
        changes[name] = {}
        for key in ("n3", "p1", "hit", "recovered", "similar", "typed", "duplicate"):
            vs = lambda n: np.array([r[key] for r in res if r["method"] == n])
            changes[name][key] = paired(vs(name) - vs(base))
        print(
            name,
            *[
                round(a[k], 4)
                for k in ("n3", "hit", "recovered", "similar", "typed", "duplicate", "changed")
            ],
        )
    write_csv(OUT / "per_episode.csv", res)
    write_csv(OUT / "overall.csv", tab)
    dump(OUT / "summary.json", dict(results=tab, changes=changes), True)


if __name__ == "__main__":
    run()
