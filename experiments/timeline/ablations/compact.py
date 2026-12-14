"""Test low-compute alternatives with all seeds retained. Keep separate from the frozen report."""

import strict_replay
from common import *
from episode_score import *
from joint import aux, support, votes, joint_decode, choose_rule
from verify_final import POLICIES, stricter, avg
from order import infer, learn, METHODS
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score
from contextlib import nullcontext
import argparse

DEST = ROOT / "compact"
PREFIX = "isolated_counts"
FULL = ["motion_special", "motion_focused", "motion_clean"]
LOW = ["motion_clean"]
LEAN = ["motion_lean"]
# All _lean and _light variants omit every kernel topic prior at inference, including in their cut models.
TRIALS = {
    "ridge": ("kernel.plain", FULL),
    "asrf_krr": ("clean_plain_asrf", FULL),
    "mix_krr": ("clean_plain_mix", FULL),
    "tcn_krr": ("clean_plain_tcn", FULL),
    "tcn": ("clean_tcn", FULL),
    "asrf_light": ("clean_asrf", LOW),
    "tcn_light": ("clean_tcn", LOW),
    "asrf_lean": ("clean_asrf", LEAN),
    "tcn_lean": ("clean_tcn", LEAN),
    "direct_lean": ("slim.direct", LEAN),
    "distill_lean": ("slim.distill", LEAN),
    "direct_light": ("slim.direct", LOW),
    "distill_light": ("slim.distill", LOW),
}


def prediction(net, test, valid):
    if net.startswith("slim."):
        path = ROOT / "slim" / net.split(".")[1] / test
        meta = read(path / "out.json")
        tr, val = split(test)
        assert tuple(meta["train"]) == tr and meta["val"] == val
        with np.load(path / "scores.npz") as z:
            return z["valid_p" if valid else "p"]
    return votes(PREFIX, [net], test, valid)


def run(job):
    kind, seed = job
    threadpool_limits(limits=1)
    name, streams = TRIALS[kind]
    net = name if name.startswith("kernel.") else name + "_" + str(seed)
    dest = DEST / kind / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "report.json").exists():
        return kind, seed, "cached"
    rows = {}
    trace = {}
    strict = {}
    cost = []
    for test in VERS:
        tr, val = split(test)
        vb = prediction(net, test, True)
        b = aux(PREFIX, streams, test, True)
        # Only validation data participates in rule choice. Don't access test predictions until rules have been fixed.
        policies = [k for k in POLICIES if "same" in b or k[0] not in ("gated", "reserve", "focus")]
        pre = {k: choose_rule(vb, b, k, val) for k in policies}
        quality = {k: cutscore(val, pre[k][1])["F10"] for k in pre}
        best = max(policies, key=quality.get)
        rule, valid = pre[best]
        prior = learn(tr)
        order = {
            k: topic_score(val, infer(vb, valid, prior, k))["F"] for k in [*METHODS, "stable_start"]
        }
        selected = max(order, key=order.get)
        p = prediction(net, test, False)
        f = aux(PREFIX, streams, test, False)
        score, ca, _ = joint_decode(p, f, best, rule=rule)
        _, cq, _ = joint_decode(p, f, best, budget=BUDGET[test])
        la = infer(p, ca, prior, selected)
        lq = infer(p, cq, prior, selected)
        rows[test] = dict(
            raw=topic_score(test, p.argmax(1)),
            topic=topic_score(test, la),
            topic_equal=topic_score(test, lq),
            natural=cutscore(test, ca),
            equal=cutscore(test, cq),
        )
        y, ref = annotations(test)
        assert np.isclose(
            f1_score(y, la, labels=np.unique(y), average="macro"), rows[test]["topic"]["F"]
        )
        strict[test] = stricter(y, ref, cq, lq)
        pt = (
            ROOT / "slim" / net.split(".")[1] / test / "model.pt"
            if net.startswith("slim.")
            else ROOT / "deep" / PREFIX / net / test / "model.pt"
        )
        pars = 0 if kind == "ridge" else read(pt.with_name("out.json"))["parameters"]
        treebytes = sum(
            t.stat().st_size
            for st in streams
            for t in (ROOT / "cuts" / PREFIX / st / test).glob("*.txt")
        )
        cost.append(dict(params=pars, neural=pt.stat().st_size if pars else 0, trees=treebytes))
        save(
            dest / (test + ".npz"),
            p=p,
            score=score,
            topic=la,
            topic_equal=lq,
            natural=ca,
            equal=cq,
            valid=valid,
        )
        trace[test] = dict(
            train=tr,
            val=val,
            selected=selected,
            policy=best,
            threshold=rule,
            boundary_valid=[[k, quality[k]] for k in policies],
            order_valid=order,
        )
        assert len(cq) == BUDGET[test] and (np.diff(cq) >= 12).all() and (np.diff(ca) >= 12).all()
    m = aggregate(rows)
    main = read(ROOT / "order" / PREFIX / "three/valid/scores.json")["validation"]
    dump(
        dest / "report.json",
        dict(
            net=net,
            streams=streams,
            metrics=m,
            folds=rows,
            vs_final=compare(rows, main["folds"]),
            strict=avg(strict),
            trace=trace,
            size={k: float(np.mean([d[k] for d in cost])) for k in cost[0]},
        ),
        True,
    )
    return kind, seed, round(m["topic"]["F"], 5), m["equal"]["H10"]


def summary_table():
    z = {}
    for kind in TRIALS:
        values = [
            read(DEST / kind / str(seed) / "report.json")
            for seed in range(1 if kind == "ridge" else 3)
        ]
        ref = values[0]
        t = dict(
            params=int(ref["size"]["params"]),
            neural_KiB=ref["size"]["neural"] / 1024,
            trees_KiB=ref["size"]["trees"] / 1024,
            seeds=len(values),
        )
        for k, s, name in [
            ("topic", "F", "topic"),
            ("raw", "F", "raw"),
            ("natural", "F10", "natural"),
            ("equal", "F10", "equal"),
            ("equal", "H10", "hits"),
            ("equal", "H5", "strict5"),
        ]:
            y = [d["metrics"][k][s] for d in values]
            t[name] = float(np.mean(y))
            t[name + "_range"] = [min(y), max(y)]
        t["both"] = float(np.mean([d["strict"]["both"] for d in values]))
        z[kind] = t
        print(
            kind,
            t["params"],
            *(round(t[k], 4) for k in ("topic", "raw", "natural", "equal", "hits", "both")),
        )
    dump(DEST / "summary.json", z, True)


if __name__ == "__main__":
    jobs = [(k, r) for k in TRIALS for r in range(1 if k == "ridge" else 3)]
    with ProcessPoolExecutor(max_workers=9) as pool:
        for ans in pool.map(run, jobs):
            print(ans, flush=True)
    summary_table()
