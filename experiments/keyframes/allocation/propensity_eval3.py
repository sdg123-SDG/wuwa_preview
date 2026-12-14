"""Explore the limits of exact second agreement. Test algorithms never see availability labels."""

from propensity3 import derived
from exposure3 import E, values
from supported3 import robust_orders, top, evaluate_auto, pergroup, summary, aggregate
from evidence3 import score_auto, keys, screen_words, measure
from base3 import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import roc_auc_score
from scipy.special import expit

REP = ROOT / "tables/exposure"
G = ("original", "B", "C", "D", "E")


def plus(q, raw, exposure, alpha):
    return pergroup(q, raw) + alpha * np.log(0.05 + exposure)


def judge(v, q, s):
    return top(q, robust_orders(v, q, s, 0.5, 3))


def pick(v):
    tr, val = split(v)
    q, z = score_auto(v, True)
    x = values(val, "dev_auto", q)
    dec = {}
    for k, m in enumerate(E["variant"]):
        trial = []
        for t in E["grid"]:
            a = judge(val, q, plus(q, z, x[:, k], t))
            r = evaluate_auto(val, q, a, True)
            trial.append(dict(strength=t, n3=r["n3"], recover=r["recovered"]))
        dec[m] = {
            "choice": max(trial, key=lambda x: (round(x["n3"], 8), -x["strength"]))["strength"],
            "trial": trial,
        }
    dump(
        ROOT / f"decisions/exposure/{v}.json",
        dict(test=v, train=tr, valid=val, spec=sha(ROOT / "exposure_plan.json"), learned=dec),
        True,
    )
    return dec


def worker(v):
    dec = pick(v)
    q, d = derived(v, "original")
    e = values(v, "auto", q)
    sv = screen_words(v, split(v)[0])
    raw, typed = sv[:2]
    truth = keys(v)
    rows = []
    summary_auc = {}
    # Historical eligibility, strictly an after-the-fact diagnostic. For clarity all seconds inside A/C/D/X are excluded.
    m = np.zeros(dur(v), int) - 1
    for r in refs(v):
        if r["status"] != "B":
            continue
        m[r["start"] : r["end"]] = 0
        m[r["t"]] = 1
    yy = m[flat(q)]
    ok = yy >= 0
    for k, a in [
        ("learned", d["availability"]),
        ("neutral", e[:, 0]),
        ("grid", e[:, 1]),
        ("hybrid", e[:, 2]),
    ]:
        summary_auc[k] = float(roc_auc_score(yy[ok], a[ok]))
    for tag in G:
        with np.load(ROOT / f"verification/seed/{tag}/{v}.npz") as f:
            z = f["trees"]
            assert np.array_equal(f["t"], flat(q))
        policy = {"base": z}
        for k, name in enumerate(E["variant"]):
            policy["p_" + name] = plus(q, z, e[:, k], E["default"])
            policy["val_" + name] = plus(q, z, e[:, k], dec[name]["choice"])
        if tag == "original":
            policy.update(d)
            for method in ["censored", "conditional", "joint", "plain", "heuristic_conditional"]:
                policy["mix_" + method] = 0.5 * pergroup(q, z) + 0.5 * pergroup(q, d[method])
            policy["mix_available"] = pergroup(q, z) + 0.5 * np.log(0.05 + expit(d["availability"]))
            policy["proposed"] = (
                0.5 * pergroup(q, z)
                + 0.25 * pergroup(q, d["censored"])
                + 0.25 * pergroup(q, d["joint"])
            )
        for kind, s in policy.items():
            t = judge(v, q, s)
            x = evaluate_auto(v, q, t)
            info = measure(v, sum(t, []), truth, raw, typed)
            rows.append(
                dict(v=v, tag=tag, method=kind, **x, typed=info["typed"], words=info["text"])
            )
    return rows, dict(v=v, **summary_auc)


def report(rows, auc):
    ms = list(dict.fromkeys(x["method"] for x in rows))
    overall = []
    ep = []
    tab = []
    delta = {}

    def metrics(row):
        return {k: a for k, a in row.items() if k not in ("v", "tag", "method")}

    for m in ms:
        subset = [x for x in rows if x["method"] == m]
        records = [
            dict(v=v, method=m, **summary([metrics(a) for a in subset if a["v"] == v]))
            for v in VERS
        ]
        ep += records
        for tag in G:
            data = [metrics(x) for x in subset if x["tag"] == tag]
            if not data:
                continue
            assert len(data) == 9
            r = aggregate(data)
            for f in ("typed", "words"):
                r[f] = sum(d[f] for d in data)
            tab.append(dict(tag=tag, method=m, **r))
        per_group = [metrics(row) for row in tab if row["method"] == m]
        res = summary(per_group)
        size = len(per_group)
        overall.append(dict(method=m, groups=size, **res))
        base = rows if size == 5 else [r for r in rows if r["tag"] == "original"]
        comparison = {}
        for field in ("n3", "p1", "hit", "recovered", "similar", "typed", "duplicate"):
            base9 = np.array(
                [
                    np.mean([a[field] for a in base if a["method"] == "base" and a["v"] == v])
                    for v in VERS
                ]
            )
            comparison[field] = paired(np.array([a[field] for a in records]) - base9)
        delta[m] = comparison
        print(
            m,
            size,
            *[round(res[k], 4) for k in ("n3", "p1", "recovered", "similar", "typed", "duplicate")],
        )
    for name, items in (
        ("predictions", rows),
        ("overall", overall),
        ("per_episode", ep),
        ("per_seed", tab),
        ("availability_auc", auc),
    ):
        write_csv(REP / (name + ".csv"), items)
    dump(
        REP / "comparison.json",
        dict(
            means=overall,
            comparison=delta,
            auc=summary([{k: v for k, v in x.items() if k != "v"} for x in auc]),
        ),
        True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        output = list(pool.map(worker, VERS))
    report(sum((a for a, b in output), []), [b for a, b in output])
