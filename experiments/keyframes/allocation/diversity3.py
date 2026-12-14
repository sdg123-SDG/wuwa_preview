"""Score and diversity remain separate. Validation-only policy with fixed tolerance."""

from deployed3 import *
from metrics3 import ham, metrics
from concurrent.futures import ProcessPoolExecutor

PARAMS = (
    [("base", 0.0)]
    + [("mmr", x) for x in (0.1, 0.25, 0.5, 0.8, 1.2)]
    + [("hard", x) for x in (3, 5, 7, 9, 12, 15)]
    + [("dpp", x) for x in (0.1, 0.25, 0.5, 0.8, 1.2)]
)


def key(p):
    return f"{p[0]}_{p[1]}"


def order_one(score, dist, name, u, budget=3):
    z = (score - score.mean()) / max(1e-5, score.std())
    keep = []
    n = len(score)
    k = min(n, budget)
    if name == "base" or n == 1:
        return np.argsort(-score, kind="stable")[:k].tolist()
    if name == "dpp":
        K = np.exp(-dist.astype("f8") / 14) + np.eye(n) * 1e-5
    for _ in range(k):
        v = z.copy()
        if keep:
            d = dist[:, keep].min(1)
            if name == "hard":
                if (d >= u).any():
                    v[d < u] = -np.inf
            elif name == "mmr":
                v -= u * np.maximum(0.0, 1 - d.astype("f8") / 19.0)
            elif name == "dpp":
                B = K[:, keep]
                # Incremental log determinant of the similarity Gram matrix, quality log factor z.
                remain = 1.00001 - (B * np.linalg.solve(K[np.ix_(keep, keep)], B.T).T).sum(1)
                v += u * np.log(np.maximum(1e-5, remain))
            else:
                raise ValueError(name)
        v[keep] = -np.inf
        keep.append(int(np.argmax(v)))
    return keep


def decode(v, q, s, param):
    return {r["j"]: order_one(s[j], ham(h(v)[r["t"]]), *param) for r, j in slices(q)}


def valmetrics(model, v):
    val = split(v)[1]
    q = query(v, "val")
    s = loadscore(v, model, "val")
    scores = []
    for p in PARAMS:
        sel = decode(val, q, s, p)
        rr = evaluate(val, sel, True)
        scores.append(rr)
    ok = [i for i, m in enumerate(scores) if m["n3"] >= scores[0]["n3"] - 0.005 - 1.0e-12]
    best = max(ok, key=lambda i: (scores[i]["distinct"], scores[i]["n3"], -i))
    # Ties on both objectives keep the earliest (least aggressive in the same family).
    return best, scores


def evaluate_diversity(job):
    model, v = job
    best, vl = valmetrics(model, v)
    q = layout(v)
    s = loadscore(v, model)
    q0 = layout(v, "auto")
    s0 = loadscore(v, model, "auto")
    epochs = []
    autos = []
    first = order(q, s)
    first0 = order(q0, s0)
    for i, p in enumerate(PARAMS):
        sel = decode(v, q, s, p)
        auto = decode(v, q0, s0, p)
        assert all(sel[j][0] == first[j][0] for j in sel)
        assert all(auto[j][0] == first0[j][0] for j in auto)
        d = evaluate(v, sel)
        a = evaluate_auto(v, q0, top(q0, auto))
        epochs.append(d)
        autos.append(a)
    return dict(v=v, best=best, grid=epochs, val=vl, auto=autos)


def summarize(model, runs):
    info = ROOT / "tables" / "diversity" / model
    details = []
    grid = []
    decisions = {}
    autos = []
    tests = []
    for ix, row in enumerate(runs):
        v = row["v"]
        tr, val = split(v)
        b = row["best"]
        d = row["grid"][b]
        a = row["auto"][b]
        decisions[v] = dict(
            held=v,
            valid=val,
            params=PARAMS[b],
            valid_base=row["val"][0],
            valid_chosen=row["val"][b],
        )
        tests.append(d)
        autos.append(a)
        for i, p in enumerate(PARAMS):
            details.append(
                dict(
                    v=v,
                    valid=val,
                    name=key(p),
                    selected=int(i == b),
                    valid_n3=row["val"][i]["n3"],
                    valid_distinct=row["val"][i]["distinct"],
                    **row["grid"][i],
                )
            )

    def entry(name, r, aut):
        stat = aggregate(aut)
        return dict(
            name=name,
            **summary(r),
            auto_n3=stat["n3"],
            auto_exact=stat["recovered"],
            auto_near=stat["similar"],
            auto_distinct=stat["distinct"],
            auto_dup=stat["duplicate"],
        )

    for i, p in enumerate(PARAMS):
        grid.append(entry(key(p), [r["grid"][i] for r in runs], [r["auto"][i] for r in runs]))
    grid.append(entry("policy", tests, autos))
    write_csv(info / "per_episode.csv", details)
    write_csv(info / "grid.csv", grid)
    dump(info / "summary.json", dict(model=model, decisions=decisions, grid=grid), True)
    print(model, [key(a["params"]) for a in decisions.values()])
    for e in grid:
        if e["name"] in ("base_0.0", "policy", "mmr_0.5", "hard_7", "hard_12", "dpp_0.5"):
            print(
                e["name"],
                *[
                    round(e[k], 4)
                    for k in ("n3", "p3", "distinct", "dup", "auto_n3", "auto_exact", "auto_near")
                ],
            )


def run(models):
    with ProcessPoolExecutor(9) as pool:
        for model in models:
            out = list(pool.map(evaluate_diversity, [(model, v) for v in VERS]))
            summarize(model, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="*", default=["fixed"])
    run(p.parse_args().models)
