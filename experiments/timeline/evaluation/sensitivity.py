"""Box threshold changes and one-vote-per-human-chapter evaluation. No retraining, tuning or reranking."""

import strict_replay
from common import *
from screen import overlap
from block_score import summary, old_predictions
from episode_score import annotations, macro_f1, HIST, IDLE, NUM
import gzip
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from threadpoolctl import threadpool_limits


def readrows(path, keys):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for t, line in enumerate(stream):
            if t in keys:
                rec = json.loads(line)
                assert rec["second"] == t
                yield t, [q for q in rec["blocks"] if q["text"].strip() and "category" in q]


def assign(iou, gate):
    ii, jj = linear_sum_assignment(np.where(iou >= gate, 1000 + iou, 0), maximize=True)
    return [(a, b) for a, b in zip(ii, jj) if iou[a, b] >= gate]


GATES = (0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80)


def points(row):
    if not row:
        return np.zeros((0, 4), float)
    xy = np.array([r["quad_px"] for r in row], float) / [1280, 720]
    return np.hstack([xy.min(1), xy.max(1)])


def one(v):
    threadpool_limits(1)
    g = gold()
    mask = (g["v"] == v) & (g["src"] != "bulk")
    ids = np.flatnonzero(mask)
    seconds = set(g["t"][mask])
    out = {
        q: {k: np.full(len(g["v"]), -1, int) for k in ("old", "small", "ensemble", "mentions")}
        for q in GATES
    }
    z = dict(np.load(ROOT / "mentions/isolated/predictions" / ("v" + v + ".npz")))
    for mode, f in [
        ("old", HIST.parents[1] / "refine/timeline" / ("v" + v + ".jsonl.gz")),
        ("new", ROOT / f"deliver/v{v}/blocks.jsonl.gz"),
    ]:
        assert f.exists(), f
        for t, row in readrows(f, seconds):
            ix = np.flatnonzero(mask & (g["t"] == t))
            rbox = g["box"][ix]
            u = overlap(rbox, points(row))[0]
            if mode == "new":
                mention = z["category"][z["second"] == t]
                assert len(mention) == len(row)
            for gate in GATES:
                for a, b in assign(u, gate):
                    if mode == "old":
                        out[gate]["old"][ix[a]] = CLASSES.index(row[b]["category"])
                    else:
                        out[gate]["small"][ix[a]] = CLASSES.index(row[b]["category"])
                        out[gate]["ensemble"][ix[a]] = CLASSES.index(row[b]["ensemble_category"])
                        out[gate]["mentions"][ix[a]] = int(mention[b])
    return ids, {q: {k: p[ids] for k, p in t.items()} for q, t in out.items()}


def box_audit():
    g = gold()
    with ProcessPoolExecutor(max_workers=9) as pool:
        r = list(pool.map(one, VERS))
    exp = g["src"] != "bulk"
    meta = read(ROOT / "diagnostics/blocks.json")["methods"]
    base = old_predictions(g)["old_960_static"]
    results = {}
    for gate in GATES:
        out = {}
        for k in ("old", "small", "ensemble", "mentions"):
            p = np.full(len(exp), -1, int)
            for ids, row in r:
                p[ids] = row[gate][k]
            rep = summary(g, p)
            if gate == 0.5:
                if k == "old":
                    assert np.array_equal(p[exp], base[exp]), int(np.sum(p[exp] != base[exp]))
                if k != "mentions":
                    assert all(
                        meta[k][j] == rep[j] for j in ("end", "conditional", "matched", "correct")
                    )
                else:
                    assert rep["end"] == read(ROOT / "mentions/isolated/scores.json")["all"]["end"]
            fg = CLASSES.index("无信息")
            y = g["label"]
            metric = []
            for v in VERS:
                m = exp & (g["v"] == v)
                # Preserve false positives predicted on empty-information blocks in both alternate metrics.
                subset = sorted(set(y[m]) - {fg})
                union = sorted((set(y[m]) | set(p[m])) - {-1})
                f1 = lambda keys: f1_score(
                    y[m], p[m], labels=keys, average="macro", zero_division=0
                )
                metric.append([f1(subset), f1(union)])
            out[k] = dict(
                end=rep["end"],
                matched=rep["matched"],
                correct=rep["correct"],
                conditional=rep["conditional"],
                content_macro=float(np.mean(metric, axis=0)[0]),
                union_macro=float(np.mean(metric, axis=0)[1]),
                content_n=int((exp & (y != fg)).sum()),
                content_matched=int((exp & (y != fg) & (p >= 0)).sum()),
                content_correct=int((exp & (y != fg) & (p == y)).sum()),
            )
        print(gate, [(k, d["matched"], round(d["end"], 4)) for k, d in out.items()], flush=True)
        results[f"{gate:.2f}"] = out
    return results


def chapters():
    rows = {}
    for v in VERS:
        y, refs = annotations(v)
        edges = np.r_[0, refs, len(y)]
        truth = y[edges[:-1]]
        length = np.diff(edges)
        pred = {
            "old": np.load(HIST / "runs/paired_roles" / v / "predictions.npz")["labels"],
            "main": np.load(ROOT / f"deliver/v{v}/seconds.npz")["topic"],
            "light": np.load(ROOT / f"slim/portable/direct_0/{v}/independent/seconds.npz")["topic"],
        }
        rows[v] = {}
        for method, q in pred.items():
            assert np.array_equal(y, np.repeat(truth, length))
            votes = np.add.reduceat(np.eye(NUM, dtype=int)[q], edges[:-1], axis=0)
            assert np.array_equal(votes.sum(1), length)
            labels = votes.argmax(1)
            labels[(votes == votes.max(1, keepdims=True)).sum(1) > 1] = -1

            def score(take):
                good = int(np.sum((labels == truth) & take))
                f = macro_f1(truth[take], labels[take])
                check = f1_score(
                    truth[take],
                    labels[take],
                    labels=np.unique(truth[take]),
                    average="macro",
                    zero_division=0,
                )
                assert np.isclose(f, check)
                return dict(
                    n=int(take.sum()),
                    ties=int(np.sum((labels < 0) & take)),
                    good=good,
                    accuracy=good / int(take.sum()),
                    F=f,
                )

            nonidle = truth != IDLE
            subset = {
                "all": np.ones(len(length), bool),
                "active": nonidle,
                "short": nonidle & (length <= 30),
                "normal": nonidle & (length > 30),
            }
            rows[v][method] = {k: score(mask) for k, mask in subset.items() if mask.any()}
    totals = {}
    for method in rows[VERS[0]]:
        totals[method] = {}
        for subset in ("all", "active", "short", "normal"):
            valid = [r[method][subset] for r in rows.values() if subset in r[method]]
            totals[method][subset] = {
                k: (
                    sum(x[k] for x in valid)
                    if k in ("n", "ties", "good")
                    else float(np.mean([x[k] for x in valid]))
                )
                for k in valid[0]
            }
    assert totals["main"]["all"]["n"] == 497
    print(
        {
            k: ([a["good"] for a in r.values()], round(r["active"]["F"], 4))
            for k, r in totals.items()
        }
    )
    return dict(folds=rows, total=totals)


if __name__ == "__main__":
    ans = dict(ocr=box_audit(), chapters=chapters())
    dump(ROOT / "diagnostics/sensitivity.json", ans, True)
