"""Score already-generated automatic choices. Ground truth is read for scoring only."""

from combine3 import *
from metrics3 import disc, hdist, h, div_features
from scipy.optimize import linear_sum_assignment


def match_distance(v, y, t, dt=None, maxh=None):
    if not len(y) or not len(t):
        return []
    delta = np.abs(np.subtract.outer(y, t))
    hh = hdist(h(v)[np.array(y), None], h(v)[np.array(t)][None, :])
    b = np.ones_like(delta, bool)
    if dt is not None:
        b &= delta <= dt
    if maxh is not None:
        b &= hh <= maxh
    # First cardinality, then prioritize exact and nearer pairs.
    cost = np.where(b, 1.0e6 + (delta == 0) * 10 - delta / 100000.0 - hh / 1000000.0, 0.0)
    i, j = linear_sum_assignment(cost, maximize=True)
    return [(int(i0), int(j0)) for i0, j0 in zip(i, j) if b[i0, j0]]


def match_intervals(q, ref, limit=0.5):
    tl = np.array([[r["start"], r["end"]] for r in q])
    tr = np.array([[r["start"], r["end"]] for r in ref])
    inter = np.minimum(tl[:, None, 1], tr[:, 1]) - np.maximum(tl[:, None, 0], tr[:, 0])
    union = np.maximum(tl[:, None, 1], tr[:, 1]) - np.minimum(tl[:, None, 0], tr[:, 0])
    iou = inter.clip(0) / union
    i, j = linear_sum_assignment(np.where(iou >= limit, 1000 + iou, 0), maximize=True)
    return {int(y): (int(x), float(iou[x, y])) for x, y in zip(i, j) if iou[x, y] >= limit}


def top(q, sel):
    return [[r["t"][i] for i in sel[r["j"]]] for r in q]


def positives(v, clean=False):
    return [t for r in test_labs(v, clean) for t, g in zip(r["t"], r["g"]) if g > 0]


def credit(r, chosen):
    g = {t: (2**s - 1) for t, s in zip(r["t"], r["g"]) if s > 0}
    ideal = disc[: len(g)] @ np.sort(list(g.values()))[::-1][:3]
    pred = np.array([g.get(t, 0) for t in chosen])
    return dict(
        n3=float(disc[: len(pred)] @ pred / ideal),
        p1=int(bool(len(pred)) and pred[0] > 0),
        hit=int((pred > 0).any()),
        r3=float((pred > 0).sum() / len(g)),
    )


def uniform(q):
    return [
        [
            int(t)
            for t in np.asarray(r["t"])[
                np.argsort(abs((np.arange(len(r["t"])) + 0.5) / len(r["t"]) - 0.5))[:3]
            ]
        ]
        for r in q
    ]


def valid_choices(q, chosen):
    assert len(chosen) == len(q)
    for r, row in zip(q, chosen):
        assert len(row) <= 3 and all(r["start"] <= t < r["end"] for t in row)
        assert len(set(row)) == len(row) and set(row) <= set(r["t"])


def evaluate_auto(v, q, chosen, clean=False, details=False):
    valid_choices(q, chosen)
    gold = refs(v)
    pairs = match_intervals(q, gold)
    y = positives(v, clean)
    truth = set(y)
    pred = [t for row in chosen for t in row]
    assert len(y) == len(truth) and len(set(pred)) == len(pred)
    reach = flat(q).tolist()
    matched = []
    rows = []
    targets = []
    for r in test_labs(v, clean):
        ix, iou = pairs.get(r["j"], (None, 0.0))
        ts = chosen[ix] if ix is not None else []
        rr = credit(r, ts)
        g = {t for t, k in zip(r["t"], r["g"]) if k > 0}
        cap = 0
        if ix is not None:
            matched.append(rr)
            avail = [t for t in q[ix]["t"] if t in g]
            cap = credit(r, avail[:3])["n3"]
        targets.append(
            dict(
                v=v,
                ref_start=r["start"],
                ref_idx=r["j"],
                ref_end=r["end"],
                auto=ix,
                iou=iou,
                status=r["status"],
                n=len(g),
                pos=" ".join(map(str, sorted(g))),
                pred=" ".join(map(str, ts)),
                ceiling=cap,
                **rr,
            )
        )
        rows.append(rr)
    if details:
        return targets
    eq = len(set(pred) & truth)
    reach_y = len(truth & set(reach))
    match = match_distance(v, y, pred, 2, 6)
    avail = len(match_distance(v, y, reach, 2, 6))
    auto_cap = sum(min(3, sum(t in truth for t in r["t"])) for r in q)
    no = [r for r in gold if r["status"] == "A" and r["j"] in pairs]
    no_rej = sum(not chosen[pairs[r["j"]][0]] for r in no)
    cap = float(np.mean([t["ceiling"] for t in targets]))
    assert eq <= auto_cap <= reach_y and eq <= len(match) <= avail
    div = summary([div_features(v, t) for t in chosen if t]) if pred else {}
    return dict(
        **summary(rows),
        matched_n3=summary(matched)["n3"],
        iou_ceiling=cap,
        n_labels=len(truth),
        all_refs=len(gold),
        paired_all=len(pairs),
        rank_ref=len(rows),
        rank_match=len(matched),
        chapters=len(q),
        candidates=len(reach),
        proposed=len(pred),
        nonempty=sum(bool(row) for row in chosen),
        reachable=reach_y,
        available=avail,
        budget=auto_cap,
        recovered=eq,
        similar=len(match),
        precision=eq / max(len(pred), 1),
        recall=eq / len(y),
        tolerant=len(match) / len(y),
        a_matched=len(no),
        a_rejected=no_rej,
        distinct=div.get("distinct"),
        duplicate=div.get("dup"),
    )


SUM = "n_labels all_refs paired_all rank_ref rank_match chapters candidates proposed nonempty reachable available budget recovered similar a_matched a_rejected".split()


def aggregate(rows):
    x = summary(rows)
    for k in SUM:
        x[k] = int(sum(r[k] for r in rows))
    x["all_recall"] = x["recovered"] / x["n_labels"]
    x["all_precision"] = x["recovered"] / max(1, x["proposed"])
    x["all_tolerant"] = x["similar"] / x["n_labels"]
    return x


def exact_reference(v, sel):
    # Per positive chapter: number of selected seconds and one-to-one pHash-equivalent seconds.
    m = Counter()
    for r in test_labs(v):
        y = [t for g, t in zip(r["g"], r["t"]) if g > 0]
        t = [r["t"][j] for j in sel[r["j"]]]
        m.update(
            dict(
                n=len(y),
                pred=len(t),
                exact=len(set(t) & set(y)),
                similar=len(match_distance(v, y, t, 2, 6)),
                equivalent=len(match_distance(v, y, t, None, 6)),
                budget=min(len(y), 3),
            )
        )
    return dict(m)


def auto_multi(models, tag):
    path = ROOT / "tables" / tag
    out = []
    metrics = []
    rq = []
    for model in models:
        eps = []
        observed = Counter()
        for v in VERS:
            q = layout(v, "auto")
            if model == "uniform":
                a = uniform(q)
            elif model == "first":
                a = [r["t"][:3] for r in q]
            elif model == "ocr_count":
                z = np.load(ROOT / f"seconds/{v}.npz")["ocr"]
                a = top(q, order(q, z[flat(q), 2]))
            else:
                a = top(q, order(q, loadscore(v, model, "auto")))
                b = order(layout(v), loadscore(v, model, "test"))
                observed.update(exact_reference(v, b))
            ep = evaluate_auto(v, q, a)
            metrics.append(dict(model=model, v=v, **ep))
            eps.append(ep)
            rq.extend(dict(model=model, **x) for x in evaluate_auto(v, q, a, details=True))
        row = dict(model=model, **aggregate(eps))
        out.append(row)
        print(
            model,
            row["rank_match"],
            row["reachable"],
            row["budget"],
            row["recovered"],
            row["similar"],
            round(row["n3"], 4),
            dict(observed),
            flush=True,
        )
    write_csv(path / "deployed.csv", out)
    write_csv(path / "per_episode.csv", metrics)
    write_csv(path / "matched.csv", rq)
    dump(path / "deployed.json", out, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "models",
        nargs="*",
        default=[
            "uniform",
            "first",
            "ocr_count",
            "lambda_time",
            "lambda_full",
            "binary_brief",
            "fixed",
        ],
    )
    p.add_argument("--tag", default="initial_auto")
    args = p.parse_args()
    auto_multi(args.models, args.tag)
