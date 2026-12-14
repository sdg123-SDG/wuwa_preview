"""Freeze each fold's choices using only its next episode and saved validation predictions."""

from supported3 import *
from concurrent.futures import ProcessPoolExecutor

STRENGTH = {"base": 0.0, "gentle": 0.25, "medium": 0.5}


def extraction(v, model, trial, post, dev=False):
    modes, penalty, bounds = TRIALS[trial]
    actual = ["dev_" + m for m in modes] if dev else modes
    q, y = merge(v, model, actual, penalty)
    o = robust_orders(v, q, y, STRENGTH[post], bounds)
    return q, y, o, top(q, o)


def calibration(v):
    tr, val = split(v)
    spec = read(ROOT / "devplan.json")
    rows = []
    for m in spec["targets"]:
        for view in ("auto", "phase5", "phase10", "shift-3", "shift3"):
            with np.load(ROOT / f"pred/dev_{view}/{m}/{val}.npz") as z:
                assert str(z["owner"]) == v and tuple(z["train"]) == tr and str(z["v"]) == val
        for trial in spec["schedules"]:
            for post in spec["post"]:
                q, y, o, chosen = extraction(val, m, trial, post, True)
                perf = evaluate_auto(val, q, chosen, clean=True)
                rows.append(
                    dict(
                        valid=val,
                        model=m,
                        trial=trial,
                        post=post,
                        passes=len(TRIALS[trial][0]),
                        n3=perf["n3"],
                        distinct=perf["distinct"],
                        exact=perf["recovered"],
                        similar=perf["similar"],
                    )
                )

    def winner(group):
        best = max(r["n3"] for r in group)
        good = [r for r in group if r["n3"] >= best - spec["eligibility"] - 1e-12]
        return max(good, key=lambda r: (r["distinct"], -r["passes"], r["n3"]))

    winners = dict(
        joint=winner(rows),
        pair=winner([r for r in rows if r["model"] == spec["fixed_model"]]),
        simple=winner([r for r in rows if r["trial"] == "original"]),
    )
    dump(
        ROOT / "decisions" / (v + ".json"),
        dict(held=v, train=tr, valid=val, selected=winners, plan=sha(ROOT / "devplan.json")),
        True,
    )
    return [dict(test=v, **r) for r in rows]


def selection(v, strategy="joint"):
    p = read(ROOT / "decisions" / (v + ".json"))
    assert p["held"] == v and p["valid"] == split(v)[1]
    m = p["selected"][strategy]
    return m, extraction(v, m["model"], m["trial"], m["post"])


def evaluate_all():
    rows = []
    agg = []
    aligned_refs = []
    for strategy in ("joint", "pair", "simple"):
        parts = []
        pols = []
        for v in VERS:
            m, (q, y, o, chosen) = selection(v, strategy)
            a = evaluate_auto(v, q, chosen)
            parts.append(a)
            pols.append(m)
            rows.append(
                dict(
                    policy=strategy,
                    v=v,
                    valid=m["valid"],
                    model=m["model"],
                    trial=m["trial"],
                    post=m["post"],
                    valid_score=m["n3"],
                    **a,
                )
            )
            aligned_refs.extend(
                dict(policy=strategy, **r) for r in evaluate_auto(v, q, chosen, details=True)
            )
        out = aggregate(parts)
        agg.append(dict(policy=strategy, **out))
        print(
            strategy,
            out["recovered"],
            out["similar"],
            *[round(out[k], 4) for k in ("n3", "hit", "distinct", "duplicate")],
        )
        print(
            "choices",
            Counter(r["model"] for r in pols),
            Counter(r["trial"] for r in pols),
            Counter(r["post"] for r in pols),
        )
    dr = ROOT / "tables" / "validated"
    dump(dr / "report.json", agg, True)
    for name, data in (("overall", agg), ("per_episode", rows), ("matched", aligned_refs)):
        write_csv(dr / (name + ".csv"), data)


def run_all():
    assert read(ROOT / "verification/devdata.json")["plan"] == sha(ROOT / "devplan.json")
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(calibration, VERS))
    write_csv(ROOT / "tables" / "validated" / "choices.csv", [r for a in rows for r in a])
    evaluate_all()


if __name__ == "__main__":
    run_all()
