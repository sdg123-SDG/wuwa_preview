"""Use an independent 3-head change detector in the low-compute path. Preserve adjacent equal-topic labels."""

import strict_replay
from episode_score import *
from common import *
from order import infer, learn, METHODS
from verify_final import stricter, avg
from collections import defaultdict
from strict_replay import tree_check
import argparse

DEST = ROOT / "slim/fixed"


def evaluate():
    stats = {}
    delta = {}
    loop = [("direct", i) for i in range(3)] + [("distill", i) for i in range(3)]
    for family, seed in loop:
        name = f"{family}_{seed}"
        rows = defaultdict(dict)
        test_strict = defaultdict(dict)
        audit = {}
        source = ROOT / "slim" / name
        dst = DEST / name
        main = read(ROOT / f"compact/{family}_lean/{seed}/report.json")
        for v in VERS:
            tr, val = split(v)
            a = dict(np.load(source / v / "scores.npz"))
            p = a["p"]
            q = a["valid_p"]
            scores = dict(np.load(ROOT / "cuts/isolated_counts/motion_lean" / v / "scores.npz"))
            vc = natural_cuts(scores["validation"], scores["rule"])
            assert tuple(scores["rule"]) == validate_rule(val, scores["validation"])
            assert np.array_equal(scores["natural"], natural_cuts(scores["score"], scores["rule"]))
            assert np.array_equal(scores["equal"], equal_cuts(scores["score"], BUDGET[v]))
            prior = learn(tr)
            valid = {
                k: topic_score(val, infer(q, vc, prior, k))["F"] for k in [*METHODS, "stable_start"]
            }
            best = max(valid, key=valid.get)
            cpu = dict(np.load(ROOT / "slim/portable" / name / v / "seconds.npz"))
            dyn_orig = dict(np.load(ROOT / f"compact/{family}_lean/{seed}/{v}.npz"))
            audit[v] = dict(
                changed_seconds=int(np.sum(cpu["topic"] != dyn_orig["topic"])),
                different_times=sorted(
                    set(map(int, cpu["cuts"])) ^ set(map(int, dyn_orig["natural"]))
                ),
                probability_error=float(np.max(abs(cpu["p"] - p))),
            )
            outputs = {}
            for k in ("none", "duration", "validation", "cpu"):
                key = best if k in ("validation", "cpu") else k
                z = cpu["p"] if k == "cpu" else p
                nat, eq = (infer(z, scores[t], prior, key) for t in ("natural", "equal"))
                rows[k][v] = dict(
                    raw=topic_score(v, z.argmax(1)),
                    topic=topic_score(v, nat),
                    topic_equal=topic_score(v, eq),
                    equal=cutscore(v, scores["equal"]),
                    natural=cutscore(v, scores["natural"]),
                )
                test_strict[k][v] = stricter(*annotations(v), scores["equal"], eq)
                outputs[k] = nat
                outputs[k + "_equal"] = eq
            audit[v].update(
                val_topic=valid,
                method=best,
                fixed_cpu_seconds=int(np.sum(outputs["cpu"] != outputs["validation"])),
            )
            save(
                dst / v / "results.npz", **outputs, natural=scores["natural"], equal=scores["equal"]
            )
            dump(
                dst / v / "settings.json",
                dict(
                    threshold=scores["rule"].tolist(),
                    order=best,
                    train=tr,
                    val=val,
                    prior={k: x.tolist() for k, x in prior.items()},
                ),
            )
        results = {
            k: dict(metrics=aggregate(m), folds=m, strict=avg(test_strict[k]))
            for k, m in rows.items()
        }
        stats[name] = results
        delta[name] = audit
        print(
            name,
            [
                (k, round(r["metrics"]["topic"]["F"], 4), r["strict"]["both"])
                for k, r in results.items()
            ],
            sum(a["fixed_cpu_seconds"] for a in audit.values()),
        )
    dump(DEST / "comparisons.json", stats, True)
    dump(DEST / "cpu_differences.json", delta, True)


if __name__ == "__main__":
    checks = [tree_check(("counts", "lean", v)) for v in VERS]
    dump(DEST / "tree_replay.json", checks, True)
    evaluate()
