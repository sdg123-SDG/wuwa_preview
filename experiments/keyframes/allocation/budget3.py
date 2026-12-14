"""Fixed output vs learned 1-3 images and optional A/B abstention. Do not reward suppressing the denominator."""

from diversity3 import *
from need3 import need_output
from concurrent.futures import ProcessPoolExecutor


def policy_choices(v, q, orderings, part, gate="mix", rule="safe", budget="three", hard=0):
    info = need_output(v, part, gate, rule)
    assert len(q) == len(info["keep"])
    chosen = []
    for i, (r, row) in enumerate(zip(q, orderings)):
        assert r["j"] == i
        n = (
            int(info["count"][i])
            if budget == "predict"
            else {"one": 1, "two": 2, "three": 3}[budget]
        )
        take = []
        if info["keep"][i]:
            for t in row:
                if hard and any(int(hdist(h(v)[t], h(v)[u])) < hard for u in take):
                    continue
                take.append(t)
                if len(take) >= n:
                    break
        chosen.append(take)
    return chosen


def variable_metrics(v, q, b, clean=True):
    valid_choices(q, b)
    ep = []
    g = 0
    tp = 0
    out = 0
    for r in test_labs(v, clean):
        t = b[r["j"]]
        y = {k for k, a in zip(r["t"], r["g"]) if a > 0}
        hits = len(y & set(t))
        tp += hits
        out += len(t)
        g += len(y)
        ep.append(
            dict(
                **credit(r, t),
                precision=hits / len(t) if len(t) else 0.0,
                num=len(t),
                matched=min(3, len(y)) == len(t),
                abs_error=abs(min(3, len(y)) - len(t)),
                shown=int(len(t) > 0),
                distinct=div_features(v, t)["distinct"] if len(t) else 0.0,
            )
        )
    return dict(**summary(ep), tp=tp, returned=out, total=g)


POLICIES = {
    "one": ("always", "safe", "one", 0),
    "two": ("always", "safe", "two", 0),
    "three": ("always", "safe", "three", 0),
    "suppress_duplicates": ("always", "safe", "three", 7),
    "count": ("always", "safe", "predict", 0),
    "count_distinct": ("always", "safe", "predict", 7),
    "gate": ("mix", "safe", "three", 0),
    "gate_count": ("mix", "safe", "predict", 0),
    "gate_count_distinct": ("mix", "safe", "predict", 7),
    "gate_full": ("full", "safe", "three", 0),
    "gate_strict": ("mix", "balance", "three", 0),
}


def worker_budget(job):
    v, model, param = job
    aa = []
    bb = []
    for mode in ("ref", "auto"):
        q = layout(v, mode)
        s = loadscore(v, model, "test" if mode == "ref" else mode)
        rr = top(q, decode(v, q, s, param))
        for name, p in POLICIES.items():
            b = policy_choices(v, q, rr, mode, *p)
            if mode == "ref":
                aa.append(variable_metrics(v, q, b))
            else:
                bb.append(evaluate_auto(v, q, b, clean=False))
    return aa, bb


def run(model, param):
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(worker_budget, [(v, model, param) for v in VERS]))
    results = []
    details = []
    for i, name in enumerate(POLICIES):
        va = [a[i] for a, b in rows]
        vb = [b[i] for a, b in rows]
        a = summary(va)
        for key in ("tp", "returned", "total"):
            a[key] = sum(e[key] for e in va)
        ag = aggregate(vb)
        for v, x, y in zip(VERS, va, vb):
            details.append(dict(v=v, policy=name, **x, **{"auto_" + k: z for k, z in y.items()}))
        res = dict(policy=name, **a, **{"auto_" + k: z for k, z in ag.items()})
        results.append(res)
        print(
            name,
            round(a["n3"], 3),
            round(a["precision"], 3),
            round(a["num"], 2),
            ag["nonempty"],
            ag["proposed"],
            ag["recovered"],
            ag["similar"],
            round(ag["all_precision"], 3),
            round(ag["n3"], 3),
        )
    root = ROOT / "tables" / "budget" / model / key_param(param)
    write_csv(root / "per_episode.csv", details)
    write_csv(root / "overall.csv", results)
    dump(root / "summary.json", results, True)


def key_param(param):
    return f"{param[0]}_{param[1]}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", default="second/pair")
    p.add_argument("--method", default="mmr")
    p.add_argument("--strength", type=float, default=0.5)
    args = p.parse_args()
    run(args.model, (args.method, args.strength))
