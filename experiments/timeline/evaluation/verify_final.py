"""Independent output validation, including the stricter conditional topic check on same-topic cuts."""

import os

os.environ["WUWA_PURE"] = "1"
from strict_replay import prohibit
from common import *
from episode_score import *
from order import infer, learn, METHODS
from diagnostics import by_cut
from joint import joint_decode, choose_rule, votes, aux
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from collections import defaultdict
import argparse

POLICIES = [
    ("all", 0),
    ("balanced", 0),
    ("balanced", 8),
    ("local", 8),
    ("nudge", 8),
    ("switch", 10),
    ("gated", 9),
    ("reserve", 10),
    ("focus", 10),
    ("strong", 10),
    ("add", 9),
]


def stricter(y, b, cuts, labs):
    matched = by_cut(y, b, cuts)
    true = y[b] == y[b - 1]
    pred = labs[cuts] == labs[cuts - 1]
    same = [(i, j) for i, j in matched.items() if true[i] and pred[j]]
    both = [(i, j) for i, j in same if labs[cuts[j]] == y[b[i]]]
    n = int(true.sum())
    err = [abs(int(b[i]) - int(cuts[j])) for i, j in matched.items()]
    return dict(
        true=n,
        pred=int(pred.sum()),
        same=len(same),
        both=len(both),
        tp=len(err),
        ae=sum(err),
        recall=len(same) / n,
        labeled=len(both) / n,
        precision=len(same) / max(1, pred.sum()),
        F=2 * len(same) / max(1, n + pred.sum()),
    )


def avg(s):
    count = {"true", "pred", "same", "both", "tp", "ae"}
    out = {
        k: (
            int(sum(r[k] for r in s.values()))
            if k in count
            else float(np.mean([r[k] for r in s.values()]))
        )
        for k in s[VERS[0]]
    }
    out["mae"] = out["ae"] / max(1, out["tp"])
    return out


def check(path, export=False):
    f = Path(path)
    prefix = f.parts[0]
    root = ROOT / "joint" / f
    decoder = ROOT / "order" / f
    final = read(decoder / "scores.json")["validation"]
    result = {}
    scope = defaultdict(dict)
    for v in VERS:
        tr, val = split(v)
        info = read(root / v / "out.json")
        pred = dict(np.load(root / v / "scores.npz"))
        settings = read(decoder / v / "decoder.json")
        dec = dict(np.load(decoder / v / "topics.npz"))
        assert (
            tuple(info["train"]) == tuple(settings["train"]) == tr
            and settings["val"] == info["val"] == val
        )
        ps = [votes(prefix, info["nets"], v, x) for x in (False, True)]
        assert np.array_equal(ps[0], pred["p"]) and np.array_equal(ps[1], pred["valid_p"])
        testdata, validdata = [aux(prefix, info["streams"], v, x) for x in (False, True)]
        proposals = {key: choose_rule(ps[1], validdata, key, val) for key in POLICIES}
        sel = max(proposals, key=lambda k: cutscore(val, proposals[k][1])["F10"])
        rule, c = proposals[sel]
        assert (
            tuple(info["key"]) == sel
            and tuple(info["rule"]) == rule
            and np.array_equal(pred["valid_cuts"], c)
        )
        assert len(pred["equal"]) == BUDGET[v]
        score, picks, _ = joint_decode(ps[0], testdata, sel, rule=rule)
        _, q, _ = joint_decode(ps[0], testdata, sel, budget=BUDGET[v])
        assert (
            np.array_equal(picks, pred["natural"])
            and np.array_equal(q, pred["equal"])
            and np.array_equal(pred["score"], score)
        )
        assert np.all(np.diff(picks) >= 12) and np.all(np.diff(q) >= 12)
        learned = learn(tr)
        for key in learned:
            assert np.allclose(learned[key], settings["parameters"][key])
        methods = [*METHODS, "stable_start"]
        valid_score = {k: topic_score(val, infer(ps[1], c, learned, k))["F"] for k in methods}
        winner = max(valid_score, key=valid_score.get)
        assert winner == settings["winner"]
        y, b = annotations(v)
        xyz = np.load(HIST / "runs/paired_roles" / v / "predictions.npz")
        old_equal = equal_cuts(xyz["scores"], BUDGET[v])
        old_pred = voted_segments(xyz["raw"], old_equal, NUM)[0]
        for tag, C, topic, ref, baseline in (
            ("natural", picks, dec["validation"], xyz["cuts"], xyz["labels"]),
            ("equal", q, dec["validation_equal"], old_equal, old_pred),
        ):
            assert np.array_equal(infer(ps[0], C, learned, winner), topic)
            assert cutscore(v, C) == final["folds"][v][tag]
            F = f1_score(y, topic, labels=np.unique(y), average="macro", zero_division=0)
            assert (
                abs(F - final["folds"][v]["topic" if tag == "natural" else "topic_equal"]["F"])
                < 1.0e-10
            )
            # Maximum matching cross-check using an independent two-pointer chronological matcher.
            for tol in (5, 10):
                i = j = n = 0
                while i < len(b) and j < len(C):
                    if b[i] < C[j] - tol:
                        i += 1
                    elif C[j] < b[i] - tol:
                        j += 1
                    else:
                        n += 1
                        i += 1
                        j += 1
                assert n == final["folds"][v][tag]["tp" + str(tol)]
            scope["old_" + tag][v] = stricter(y, b, ref, baseline)
            scope["new_" + tag][v] = stricter(y, b, C, topic)
        result[v] = dict(
            validation=val,
            threshold=rule,
            method=winner,
            policy=info["winner"],
            equal=len(q),
            natural=len(picks),
            predicted_on_grid=int(np.sum(picks % 10 == 0)),
            seconds=len(y),
            raw_models=len(info["nets"]),
        )
        if export:
            dest = ROOT / "deliver" / ("v" + v)
            source = np.load(dest / "seconds.npz")
            assert np.array_equal(source["topic"], dec["validation"])
            assert np.array_equal(source["cuts"], picks)
            parts = read(dest / "chapters.json")
            assert parts[0]["start"] == 0 and parts[-1]["end_exclusive"] == len(y)
            assert all(a["end_exclusive"] == d["start"] for a, d in zip(parts, parts[1:]))
            assert np.array_equal(
                np.repeat(
                    [a["topic_id"] for a in parts], [a["end_exclusive"] - a["start"] for a in parts]
                ),
                dec["validation"],
            )
    stats = {k: avg(v) for k, v in scope.items()}
    z = dict(verified=result, per_episode=scope, strict=stats, source=path)
    dump(ROOT / "verification" / ("final_" + prefix + ".json"), z, True)
    print(
        prefix,
        [(k, s["same"], s["both"], round(s["mae"], 2)) for k, s in stats.items()],
        flush=True,
    )
    return z


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        check(folder, folder == "isolated_counts/three/valid")
