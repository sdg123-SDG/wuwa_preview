"""Evaluation for topic accuracy and chapter boundary localization. No composite score."""

from common import *
from evaluation import boundary_score, macro_f1, peaks, voted_segments
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from functools import lru_cache

NUM = len(TOPICS)
IDLE = TOPICS.index("待机倒计时")
HIST = OLD / "pairing/asrf"
BASE = {"rows": []} if os.environ.get("WUWA_INFER_ONLY") == "1" else read(HIST / "evaluation.json")
BUDGET = {d["episode"]: d["budget"] for d in BASE["rows"]}


@lru_cache(maxsize=12)
def annotations(v):
    av, y, b = av_labels(v)
    return y, np.flatnonzero(b)


def cutscore(v, cuts):
    y, ref = annotations(v)
    c = np.asarray(cuts, int)
    assert (np.diff(c) > 0).all() and not np.any((c <= 0) | (c >= len(y)))
    m = boundary_score(ref, c, y, 10)
    f = boundary_score(ref, c, y, 5)
    # Fraction of all predictions assigned to true same-category cuts.
    return dict(
        F10=m["f1"],
        P10=m["precision"],
        R10=m["recall"],
        S10=m["same_recall"],
        H10=m["same_tp"],
        F5=f["f1"],
        S5=f["same_recall"],
        H5=f["same_tp"],
        tp10=m["tp"],
        tp5=f["tp"],
        different_recall=(m["tp"] - m["same_tp"]) / max(1, m["n_true"] - m["n_same"]),
        n=len(c),
        ntrue=m["n_true"],
        nsame=m["n_same"],
    )


def topic_score(v, p):
    y, _ = annotations(v)
    assert len(y) == len(p)
    mask = y != IDLE
    return dict(F=macro_f1(y, p), active=macro_f1(y[mask], p[mask]), acc=float((y == p).mean()))


def equal_cuts(score, k, gap=12):
    cand = find_peaks(score, distance=gap)[0]
    if len(cand) < k:
        raise ValueError((len(cand), k))
    return np.sort(cand[np.argsort(-score[cand], kind="stable")[:k]])


def validate_rule(v, score, preset="standard"):
    y, ref = annotations(v)
    best = None
    if preset == "standard":
        quantiles = (0.70, 0.85, 0.93, 0.97)
        gaps = (12, 24, 36)
    else:
        quantiles = (0.60, 0.70, 0.77, 0.83, 0.87, 0.91, 0.94, 0.96, 0.98)
        gaps = (12, 18, 24, 32, 42)
    for q in quantiles:
        for gap in gaps:
            pred = peaks(score, np.quantile(score, q), gap)
            f = boundary_score(ref, pred, y)
            key = (f["f1"], -abs(len(ref) - len(pred)), gap)
            if best is None or key > best[0]:
                best = (key, q, gap)
    return tuple(best[1:])


def natural_cuts(score, rule):
    q, gap = rule
    return peaks(score, np.quantile(score, q), gap)


def segment_p(p, cuts):
    edges = np.r_[0, cuts, len(p)]
    return np.repeat(np.add.reduceat(p, edges[:-1], axis=0).argmax(1), np.diff(edges))


def summary(rows):
    assert set(rows) == set(VERS)
    totals = {"n", "H10", "H5", "tp10", "tp5", "ntrue", "nsame"}
    return {
        k: (
            int(sum(d[k] for d in rows.values()))
            if k in totals
            else float(np.mean([d[k] for d in rows.values()]))
        )
        for k in rows[VERS[0]]
    }


def aggregate(records):
    return {
        name: summary({v: row[name] for v, row in records.items()}) for name in records[VERS[0]]
    }


def history(mode="paired_roles"):
    rows = {}
    for i, v in enumerate(VERS):
        f = np.load(HIST / "runs" / mode / v / "predictions.npz")
        q = equal_cuts(f["scores"], BUDGET[v])
        y = f["raw"]
        a = cutscore(v, q)
        b = cutscore(v, f["cuts"])
        t = topic_score(v, f["labels"])
        check = BASE["rows"][i]["metrics"][mode]
        assert np.allclose(
            [a["S10"], a["F10"], b["F10"], b["S10"], t["F"]],
            [
                check["equal_same"],
                check["equal_boundary"],
                check["boundary"],
                check["same"],
                check["topic"],
            ],
        )
        rows[v] = dict(
            equal=a,
            natural=b,
            topic=t,
            raw=topic_score(v, y),
            topic_equal=topic_score(v, voted_segments(y, q, NUM)[0]),
        )
    return rows


def compare(records, base):
    return {
        scope: {
            key: paired([records[v][scope][key] - base[v][scope][key] for v in VERS])
            for key in records[VERS[0]][scope]
            if key in {"F", "active", "acc", "S10", "F10", "S5", "F5"}
        }
        for scope in set(records[VERS[0]]) & set(base[VERS[0]])
    }


def evaluate(v, rawscore, rule, p=None):
    s = np.asarray(rawscore, float)
    assert np.isfinite(s).all() and len(s) == len(annotations(v)[0])
    q = equal_cuts(s, BUDGET[v])
    cuts = natural_cuts(s, rule)
    out = dict(equal=cutscore(v, q), natural=cutscore(v, cuts))
    arrays = dict(score=s, equal=q, natural=cuts, rule=rule)
    if p is not None:
        assert np.isfinite(p).all() and p.shape == (len(s), NUM)
        raw = p.argmax(1)
        pred = segment_p(p, cuts)
        pred2 = segment_p(p, q)
        out.update(
            topic=topic_score(v, pred),
            raw=topic_score(v, raw),
            topic_equal=topic_score(v, pred2),
            voted=topic_score(v, voted_segments(raw, cuts, NUM)[0]),
        )
        arrays.update(p=p, raw=raw, topic=pred, topic_equal=pred2)
    return out, arrays


def line(tag, s):
    t = s.get("topic", {})
    e = s["equal"]
    r = s["natural"]
    print(
        tag,
        *(
            round(x, 4)
            for x in (
                t.get("F", 0),
                t.get("active", 0),
                s.get("raw", {}).get("F", 0),
                r["F10"],
                r["S10"],
                e["F10"],
                e["S10"],
                e["F5"],
                e["S5"],
            )
        ),
        r["n"],
        r["H10"],
        e["H10"],
        flush=True,
    )


def finish(path, rows, tag=None):
    s = aggregate(rows)
    line(path.name if tag is None else tag, s)
    dump(
        path / "report.json", dict(metrics=s, folds=rows, vs_history=compare(rows, history())), True
    )
    return s


if __name__ == "__main__":
    for mode in BASE["summary"]:
        m = history(mode)
        line(mode, aggregate(m))
        dump(
            ROOT / "results" / ("history_" + mode + ".json"),
            dict(metrics=aggregate(m), folds=m),
            True,
        )
