"""Interchange held-out topic probabilities and cut lists; both are from the same split."""

import strict_replay
from common import *
from episode_score import *
from order import learn, infer, METHODS
from verify_final import stricter, avg
from collections import defaultdict


def evaluate(tag):
    rows = defaultdict(dict)
    strict = defaultdict(dict)
    parameters = {}
    for v in VERS:
        tr, val = split(v)
        prior = learn(tr)
        x = {}
        for label, typ in [("on", "counts"), ("off", "off")]:
            path = ROOT / "joint" / ("isolated_" + typ) / tag / "valid" / v
            info = read(path / "out.json")
            assert tuple(info["train"]) == tr and info["val"] == val
            x[label] = dict(np.load(path / "scores.npz"))
        for a, p in x.items():
            for b, c in x.items():
                prefix = a + "_" + b
                vals = {
                    k: topic_score(val, infer(p["valid_p"], c["valid_cuts"], prior, k))["F"]
                    for k in [*METHODS, "stable_start"]
                }
                winner = max(vals, key=vals.get)
                parameters[v + "_" + prefix] = dict(valid=val, scores=vals, selected=winner)
                for k in ("none", "duration", "validation"):
                    method = winner if k == "validation" else k
                    natural = infer(p["p"], c["natural"], prior, method)
                    equal = infer(p["p"], c["equal"], prior, method)
                    name = prefix + "_" + k
                    rows[name][v] = dict(
                        raw=topic_score(v, p["raw"]),
                        topic=topic_score(v, natural),
                        topic_equal=topic_score(v, equal),
                        equal=cutscore(v, c["equal"]),
                        natural=cutscore(v, c["natural"]),
                    )
                    strict[name][v] = stricter(*annotations(v), c["equal"], equal)
    out = {}
    for name, d in rows.items():
        a, b, k = name.split("_")
        if a == b:
            src = "counts" if a == "on" else "off"
            assert d == read(ROOT / f"order/isolated_{src}/{tag}/valid/scores.json")[k]["folds"]
        m = aggregate(d)
        out[name] = dict(
            metrics=m, folds=d, strict=avg(strict[name]), relative=compare(d, rows["off_off_" + k])
        )
        if tag == "three":
            print(
                name,
                *[round(m[k]["F"], 4) for k in ("raw", "topic", "topic_equal")],
                out[name]["strict"]["both"],
            )
    dump(ROOT / "diagnostics/exchange" / (tag + ".json"), out, True)
    dump(ROOT / "diagnostics/exchange" / (tag + "_decision.json"), parameters)


if __name__ == "__main__":
    for k in ("pure", "rep1", "rep2", "three"):
        evaluate(k)
