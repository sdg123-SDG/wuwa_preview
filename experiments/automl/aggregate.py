"""Combine four paired AutoML fits per fold. Re-score saved probabilities before reporting."""

from pathlib import Path
import sys, os, collections, json, csv
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent.parent
sys.path[:0] = [str(R / "progressive_20261212"), str(R / "keyframes_20261212")]
from common import VERS, split, read, gold, CLASSES
from episode_score import topic_score, cutscore, segment_p
from block_score import summary
from metrics3 import evaluate, order
from base3 import layout, write_csv
from deployed3 import top, evaluate_auto

folder = HERE / "A36"
assert len(list(folder.glob("*.json"))) == 36


def check(a, b):
    assert abs(a - b) < 1e-6, (a, b)


results = {}
winners = collections.defaultdict(collections.Counter)
trials = collections.defaultdict(list)
per = []
choices = []
g = gold()
pred = {k: np.full(len(g["label"]), -1, int) for k in ("raw", "rules")}
for v in VERS:
    B = {}
    for m in ("ocr", "topic", "boundary", "rank"):
        fn = folder / (m + "_" + v)
        y = read(Path(str(fn) + ".json"))
        info = y["info"]
        assert (
            tuple(y["train"]) == split(v)[0] and y["validation"] == split(v)[1] and y["test"] == v
        )
        assert info["rounds"] == 36 and len(info["trials"]) == 36
        assert not set(y["train"]) & {v, y["validation"]}
        winners[m].update([info["winner"]])
        tr = [a[1] for a in info["trials"]]
        trials[m].append(np.maximum.accumulate(tr))
        choices.append(
            dict(
                model=m,
                test=v,
                valid=y["validation"],
                train_n=info["train_n"],
                valid_n=info["val_n"],
                dimensions=info["features"],
                selected=info["winner"],
                best_validation=info["score"],
                first_best_trial=1 + int(np.argmax(tr)),
                search=json.dumps(info["config"]),
            )
        )
        B[m] = y

    def predfile(m):
        return np.load(folder / f"{m}_{v}.npz")

    a = predfile("ocr")
    assert (g["v"][a["idx"]] == v).all() and (g["src"][a["idx"]] != "bulk").all()
    pred["raw"][a["idx"]] = a["p"].argmax(1)
    pred["rules"][a["idx"]] = a["q"].argmax(1)
    t = predfile("topic")["p"]
    b = predfile("boundary")
    check(topic_score(v, t.argmax(1))["F"], B["topic"]["raw"]["F"])
    ep = B["boundary"]
    for cuts in ("natural", "equal"):
        check(cutscore(v, b[cuts])["F10"], ep[cuts]["F10"])
        ep[cuts].update(topic_score(v, segment_p(t, b[cuts])))
    rank = predfile("rank")
    q = layout(v, "many_auto")
    p = top(q, order(q, rank["many"]))
    check(evaluate_auto(v, q, [s[:2] for s in p])["n3"], B["rank"]["two"]["n3"])
    check(evaluate(v, order(layout(v, "ref"), rank["p"]))["n3"], B["rank"]["ref"]["n3"])
    res = {}
    for label in ("raw", "rules"):
        for k in ("end", "conditional", "correct"):
            res[label + "_" + k] = B["ocr"][label][k]
    for label in ("natural", "equal"):
        for k in ("F", "active", "F10", "P10", "R10", "F5", "H10", "S10", "H5", "n", "tp10"):
            res[label + "_" + k] = ep[label][k]
    res["second_F"] = B["topic"]["raw"]["F"]
    for label in ("ref", "original", "two", "three"):
        for k in (
            "n3",
            "p1",
            "p3",
            "r3",
            "hit",
            "recovered",
            "similar",
            "proposed",
            "candidates",
            "duplicate",
        ):
            if k in B["rank"][label]:
                res[label + "_" + k] = B["rank"][label][k]
    per.append(dict(version=v, **res))
    results[v] = res
for method, pp in pred.items():
    s = summary(g, pp)
    assert s["n"] == 2204 and s["matched"] == 2010
    for v in VERS:
        check(s["folds"][v]["end"], results[v][method + "_end"])
tot = {
    k: float(np.mean([r[k] for r in results.values()]))
    if k.split("_")[-1]
    not in {"correct", "H10", "H5", "n", "tp10", "recovered", "similar", "proposed", "candidates"}
    else sum(r[k] for r in results.values())
    for k in results["3.0"]
}
assert tot["equal_n"] == 477 and tot["two_proposed"] == 1014 and tot["three_candidates"] == 13943
d0 = read(HERE / "eda.json")
for k, field in (("natural_F", "topic"), ("natural_F10", "cuts"), ("two_n3", "match")):
    p = {"topic": "F", "cuts": "F10", "match": "n3"}[field]
    print(
        k,
        "by episode:",
        np.round([float(d0["versions"][v][field][p] - results[v][k]) for v in VERS], 4),
    )
curve = {m: np.mean(x, axis=0).tolist() for m, x in trials.items()}
out = dict(tot=tot, results=results, choices=choices, winners=winners, curve=curve)
(HERE / "flaml.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
write_csv(HERE / "flaml_folds.csv", per)
write_csv(HERE / "flaml_configs.csv", choices)
print(json.dumps(tot))
print(winners)
