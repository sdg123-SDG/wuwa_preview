"""Keep chapter scores comparable and refine their positions using predicted topic transitions only."""

from combine import *
from scipy.spatial.distance import cdist
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from collections import Counter
import argparse


def votes(prefix, nets, test, val):
    name = "valid_p" if val else "p"
    arr = []
    for tag in nets:
        if tag.startswith("kernel."):
            from branch import proba

            train, valid = split(test)
            p = proba(prefix.split("_")[0], valid if val else test, train, tag.split(".")[1])
        else:
            net_root = prefix.replace("_off", "_counts") if prefix.endswith("_off") else prefix
            if prefix.endswith("_off"):
                assert tag.startswith("cleantext")
            p = load_arrays(str(named(net_root, tag)), test)[name]
        arr.append(p)
    return averaged(arr)


@lru_cache(maxsize=170)
def outputs(prefix, k, test, val):
    file = named(prefix, "cut." + k) / test
    d = read(file / "out.json")
    assert tuple(d["train"]) == split(test)[0]
    with np.load(file / "scores.npz") as z:
        keys = {"all": "all", "same": "same", "switch": "switch"}
        pre = "valid_" if val else ""
        return (
            {k: z[pre + s] for k, s in keys.items() if pre + s in z.files}
            if "all" in z
            else {"all": z["validation" if val else "score"]}
        )


def aux(prefix, streams, test, val):
    a = [outputs(prefix, s, test, val) for s in streams]
    f = {}
    for k in ("all", "same", "switch"):
        u = [b[k] for b in a if k in b]
        if u:
            f[k] = averaged(u)
    return f


def transitions(p):
    trace = topic_path(p, 6.0)
    idx = np.flatnonzero(np.diff(trace)) + 1
    med = gaussian_filter1d(np.r_[0.0, np.diff(trace) != 0].astype(float), 1.8) * 4.45
    gradient = shifted(p)
    return idx, med, gradient


def move(anchors, peaks, grade, radius=10, gap=12):
    peaks = peaks.copy()
    if not len(anchors) or not len(peaks) or radius == 0:
        return peaks
    distance = abs(anchors[:, None] - peaks[None, :])
    a, b = linear_sum_assignment(np.where(distance <= radius, distance, 1e5))
    for i, j in sorted(zip(a, b), key=lambda pair: -grade[anchors[pair[0]]]):
        if distance[i, j] > radius:
            continue
        lo = peaks[j - 1] + gap if j else 1
        hi = peaks[j + 1] - gap if j + 1 < len(peaks) else len(grade) - 1
        peaks[j] = np.clip(anchors[i], lo, hi)
    assert np.all(np.diff(peaks) >= gap)
    return peaks


def support(p, f, variant):
    cuts, peak, gradient = transitions(p)
    main = f["all"]
    if "same" in f:
        split = f["same"] + f["switch"]
    else:
        split = main
    core = 0.65 * main + 0.35 * split
    if variant == "all":
        s = main
    elif variant == "same":
        s = f["same"]
    elif variant == "balanced":
        s = core
    elif variant == "local":
        s = core + 0.18 * gradient**2
    elif variant == "nudge":
        s = core + 0.13 * peak
    elif variant == "strong":
        s = core + 0.48 * peak
    elif variant == "switch":
        s = core + 0.15 * peak + 0.22 * gradient**2
    elif variant == "gated":
        s = (
            0.55 * main
            + 0.45 * (f["same"] * (1 - 0.5 * gradient) + f["switch"] * (0.7 + 0.4 * gradient))
            + 0.18 * peak
        )
    elif variant == "reserve":
        s = 0.55 * main + 0.55 * f["same"] + 0.32 * peak
    elif variant == "focus":
        s = 0.40 * main + 0.70 * f["same"] + 0.43 * peak
    elif variant == "add":
        s = core
    else:
        raise KeyError(variant)
    return s, cuts, gradient


def joint_decode(p, f, key, rule=None, budget=None):
    typ, rad = key
    score, anchor, grade = support(p, f, typ)
    if budget is None:
        cuts = natural_cuts(score, rule)
    else:
        cuts = equal_cuts(score, budget)
    before = cuts.copy()
    cuts = move(anchor, cuts, grade, radius=rad)
    if typ == "add":
        for a in sorted(anchor, key=lambda j: -grade[j]):
            if np.any(abs(cuts - a) < 12) or grade[a] < 0.52:
                continue
            if budget is not None:
                idx = np.argsort(score[cuts], kind="stable")
                eligible = [k for k in idx if np.min(abs(anchor - cuts[k])) >= 12]
                if not eligible:
                    continue
                cuts = np.delete(cuts, eligible[0])
            cuts = np.sort(np.r_[cuts, a])
    assert (np.diff(cuts) >= 12).all()
    if budget:
        assert len(cuts) == budget
    return score, cuts, before


def choose_rule(p, f, key, v):
    # Select the deployment cut threshold on validation. Neither the number nor positions of test labels are used.
    score, a, grade = support(p, f, key[0])
    y, ref = annotations(v)
    best = None
    for gap in (12, 18, 24, 30, 36):
        for q in (0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97):
            pred = natural_cuts(score, (q, gap))
            pred = move(a, pred, grade, radius=key[1])
            if key[0] == "add":
                for j in sorted(a, key=lambda j: -grade[j]):
                    if not np.any(abs(pred - j) < 12) and grade[j] >= 0.52:
                        pred = np.sort(np.r_[pred, j])
            metric = boundary_score(ref, pred, y)
            rank = (metric["f1"], -abs(len(pred) - len(ref)), gap)
            if best is None or rank > best[0]:
                best = (rank, q, gap, pred)
    return tuple(best[1:3]), best[3]


def stage(prefix, tag, nets, streams, variants=None):
    if variants is None:
        variants = [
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
            ("same", 0),
        ]

    def name(k):
        return k[0] + "_" + str(k[1])

    dest = ROOT / "joint" / prefix / tag
    results = {name(k): {} for k in variants}
    results.update(valid={}, valid_topic={})
    for v in VERS:
        tr, val = split(v)
        p, q = [votes(prefix, nets, v, a) for a in (False, True)]
        f, g = [aux(prefix, streams, v, a) for a in (False, True)]
        options = {}
        for key in variants:
            rule, vc = choose_rule(q, g, key, val)
            vmetric = cutscore(val, vc)
            vt = topic_score(val, segment_p(q, vc))
            n = name(key)
            score, cuts, uncorr = joint_decode(p, f, key, rule=rule)
            _, eq, eq0 = joint_decode(p, f, key, budget=BUDGET[v])
            pred = segment_p(p, cuts)
            pred_eq = segment_p(p, eq)
            m = dict(
                raw=topic_score(v, p.argmax(1)),
                topic=topic_score(v, pred),
                topic_equal=topic_score(v, pred_eq),
                equal=cutscore(v, eq),
                natural=cutscore(v, cuts),
            )
            results[n][v] = m
            info = dict(
                test=v,
                val=val,
                train=tr,
                mode=tag,
                streams=streams,
                nets=nets,
                key=key,
                rule=rule,
                validation=vmetric,
                valid_topic=vt,
                metrics=m,
            )
            arrays = dict(
                p=p,
                raw=p.argmax(1),
                score=score,
                topic=pred,
                topic_equal=pred_eq,
                natural=cuts,
                equal=eq,
                before=uncorr,
                before_equal=eq0,
                valid_p=q,
                valid_cuts=vc,
            )
            save(dest / n / v / "scores.npz", **arrays)
            dump(dest / n / v / "out.json", info)
            if key[0] != "same":
                options[n] = (info, arrays)
        for k in ("valid", "valid_topic"):
            scorefn = (
                (lambda i: i[0]["validation"]["F10"])
                if k == "valid"
                else (lambda i: i[0]["valid_topic"]["F"])
            )
            winner = max(options, key=lambda n: scorefn(options[n]))
            info, arrays = options[winner]
            results[k][v] = info["metrics"]
            save(dest / k / v / "scores.npz", **arrays)
            dump(dest / k / v / "out.json", dict(info, winner=winner))
    for n, row in results.items():
        finish(dest / n, row, tag + " " + n)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("prefix")
    a.add_argument("tag")
    a.add_argument("--nets", nargs="+", required=True)
    a.add_argument("--streams", nargs="+", required=True)
    x = a.parse_args()
    stage(x.prefix, x.tag, x.nets, x.streams)
