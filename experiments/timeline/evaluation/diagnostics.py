"""Sensitivity and error analysis. All uses of held-out labels here are evaluation only."""

from common import *
from block_score import *
from lexicon import norm
from collections import Counter, defaultdict
from sklearn.metrics import f1_score
from episode_score import annotations, history, boundary_score, macro_f1, NUM
from scipy.optimize import linear_sum_assignment
import csv


def write_csv(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fold_stats(x):
    return {k: x[k] for k in ["n", "matched", "correct", "end", "conditional", "pooled"]}


def simplified(s):
    return {
        k: s[k]
        for k in ("n", "matched", "correct", "end", "conditional", "pooled", "folds", "classes")
    }


def text_cases():
    mode = "isolated"
    g = gold()
    d = aligned(mode)
    exp = g["src"] != "bulk"
    a = old_predictions(g)["old_960_static"]
    b = np.load(ROOT / "formats" / mode / "heldout.npz")["norm_light_counts"]
    c = np.load(ROOT / "graph" / mode / "heldout.npz")["mixed"]
    e = np.load(ROOT / "sweep" / mode / "heldout.npz")["context"]
    p = dict(old=a, small=b, context=e, ensemble=c)
    y = g["label"]
    dct = {k: summary(g, z) for k, z in p.items()}
    for model, forecast in p.items():
        for v in VERS:
            i = (g["v"] == v) & exp
            true = f1_score(
                y[i], forecast[i], labels=np.unique(y[i]), average="macro", zero_division=0
            )
            assert np.isclose(dct[model]["folds"][v]["end"], true)
    assert (
        dct["ensemble"]["correct"]
        == read(ROOT / "transfer/isolated_graph/audit.json")["report"]["correct"]
    )
    ix = d["ix"]
    text = np.full(len(y), "", object)
    text[ix] = [norm(w) for w in d["words"]]
    linked = (d["reference"] >= 0) & exp
    common = (a >= 0) & linked
    # Deduplication is by first appearance, independent of any label.
    first = np.zeros(len(y), bool)
    first_region = first.copy()
    uniq = set()
    recent = {}
    for i in sorted(np.flatnonzero(common), key=lambda i: (g["v"][i], g["t"][i], g["ident"][i])):
        tag = (g["v"][i], text[i] or g["ident"][i])
        if tag not in uniq:
            first[i] = True
            uniq.add(tag)
        if tag not in recent or g["t"][i] - recent[tag] > 20:
            first_region[i] = True
        recent[tag] = int(g["t"][i])
    unknown = np.zeros(len(y), bool)
    for v in VERS:
        tr, val = split(v)
        train_words = set(text[linked & np.isin(g["v"], tr)])
        target = common & (g["v"] == v)
        unknown[target] = [s not in train_words for s in text[target]]
    frequent = np.array([len(set(g["v"][exp & (y == k)])) >= 2 for k in range(C)])
    cohorts = dict(
        explicit=exp,
        accept=g["src"] == "accept",
        edit=g["src"] == "edit",
        common=common,
        unique=first,
        episode_runs=first_region,
        novel=unknown,
        shared=common & ~unknown,
        recurring_classes=exp & frequent[y],
    )
    results = {}
    for name, cohort in cohorts.items():
        a1 = {k: summary(g, z, cohort) for k, z in p.items()}
        valid = [v for v in VERS if a1["old"]["folds"][v]["n"] > 0]
        u = {k: fold_stats(z) for k, z in a1.items()}
        for k, z in a1.items():
            u[k]["end"] = float(np.mean([z["folds"][v]["end"] for v in valid]))
        results[name] = dict(
            rows=int((cohort & exp).sum()),
            versions=valid,
            methods=u,
            contrast=paired(
                [a1["ensemble"]["folds"][v]["end"] - a1["old"]["folds"][v]["end"] for v in valid]
            ),
        )
    tab = defaultdict(Counter)
    for j in np.flatnonzero(linked):
        if len(text[j]) >= 2:
            tab[text[j]][CLASSES[y[j]]] += 1
    conflict = {
        s: u for s, u in sorted(tab.items(), key=lambda z: -sum(z[1].values())) if len(u) > 1
    }
    details = dict(
        eligible_blocks=sum(sum(t.values()) for t in tab.values()),
        conflicting_blocks=sum(sum(t.values()) for t in conflict.values()),
        words=len(tab),
        ambiguous=len(conflict),
        counts=conflict,
    )
    pairs = {k: delta(g, a, q) for k, q in p.items() if k != "old"}
    root = ROOT / "diagnostics"
    dump(
        root / "blocks.json",
        dict(cohorts=results, methods=dct, pairs=pairs, ambiguity=details),
        True,
    )
    rows = []
    for i in np.flatnonzero(exp):
        t = int(g["t"][i])
        v = g["v"][i]
        label = lambda k: CLASSES[k] if k >= 0 else "未对齐"
        rows.append(
            dict(
                episode=v,
                second=t,
                id=str(g["ident"][i]),
                origin=str(g["src"][i]),
                target=label(y[i]),
                word=d["words"][d["reference"][i]] if linked[i] else "",
                **{k: label(z[i]) for k, z in p.items()},
                unseen_in_training=int(unknown[i]) if common[i] else "",
                first_matched=int(first[i]) if common[i] else "",
            )
        )
    write_csv(root / "block_errors.csv", rows)
    per = []
    for i, cname in enumerate(CLASSES):
        z = dct["ensemble"]["classes"][cname]
        orig = dct["old"]["classes"][cname]
        per.append(
            dict(
                label=cname,
                support=z["n"],
                episodes=len(set(g["v"][exp & (y == i)])),
                matched=z["matched"],
                correct=z["correct"],
                predicted=z["pred"],
                F_before=orig["end"],
                F_after=z["end"],
                F_if_matched=z["conditional"],
                recall=z["correct"] / z["n"],
                precision=z["correct"] / max(1, z["pred"]),
            )
        )
    write_csv(root / "block_classes.csv", per)
    print(
        "ambiguity",
        details["ambiguous"],
        details["words"],
        details["conflicting_blocks"],
        details["eligible_blocks"],
    )
    for k, z in results.items():
        print(
            k,
            z["rows"],
            len(z["versions"]),
            round(z["methods"]["old"]["end"], 3),
            round(z["methods"]["ensemble"]["end"], 3),
        )
    return results


def by_cut(y, b, c):
    cost = abs(b[:, None] - c[None, :])
    i, j = linear_sum_assignment(np.where(cost <= 10, cost, 1e7))
    m = {int(r): int(t) for r, t in zip(i, j) if cost[r, t] <= 10}
    return m


def time_diagnostics(source, decoded, dest):
    rows = []
    per = []
    labels = []
    hits = []
    summary = {}
    matrix = np.zeros((NUM, NUM), int)
    old = history()
    for v in VERS:
        y, b = annotations(v)
        p = np.load(source / v / "scores.npz")
        z = np.load(decoded / v / "topics.npz")
        prediction = z["validation"]
        example = z["duration"]
        np.add.at(matrix, (y, prediction), 1)
        r = np.load(OLD / "pairing/asrf/runs/paired_roles" / v / "predictions.npz")
        from episode_score import equal_cuts, BUDGET, topic_score, cutscore

        reference = equal_cuts(r["scores"], BUDGET[v])
        a, bp, cp = [by_cut(y, b, x) for x in (reference, p["equal"], p["natural"])]
        for i, j in enumerate(b):
            same = bool(y[j - 1] == y[j])
            eid = int(j)
            rows.append(
                dict(
                    episode=v,
                    second=eid,
                    same=int(same),
                    before=TOPICS[y[j - 1]],
                    after=TOPICS[y[j]],
                    old=int(reference[a[i]]) if i in a else "",
                    equal=int(p["equal"][bp[i]]) if i in bp else "",
                    natural=int(p["natural"][cp[i]]) if i in cp else "",
                )
            )
        topic = topic_score(v, prediction)
        nat = cutscore(v, p["natural"])
        eq = cutscore(v, p["equal"])
        per.append(
            dict(
                episode=v,
                seconds=len(y),
                old_topic=old[v]["topic"]["F"],
                raw_topic=topic_score(v, p["p"].argmax(1))["F"],
                theme=topic["F"],
                active=topic["active"],
                alternate=topic_score(v, example)["F"],
                native_n=nat["n"],
                old_native_n=old[v]["natural"]["n"],
                old_native_F=old[v]["natural"]["F10"],
                native_F=nat["F10"],
                true_n=len(b),
                budget=BUDGET[v],
                same_n=eq["nsame"],
                old_hits=old[v]["equal"]["H10"],
                new_hits=eq["H10"],
                same_before=old[v]["equal"]["S10"],
                same_after=eq["S10"],
                same5_before=old[v]["equal"]["S5"],
                same5_after=eq["S5"],
                old_F10=old[v]["equal"]["F10"],
                new_F10=eq["F10"],
                old_F5=old[v]["equal"]["F5"],
                new_F5=eq["F5"],
            )
        )
        edges = np.r_[0, p["natural"], len(y)]
        for j, (start, end) in enumerate(zip(edges, edges[1:])):
            k = prediction[start]
            assert np.all(prediction[start:end] == k)
            labels.append(
                dict(
                    episode=v,
                    index=int(j + 1),
                    start=int(start),
                    end=int(end),
                    label=TOPICS[k],
                    mean_probability=float(p["p"][start:end, k].mean()),
                    url=f"/frame/{v}/{(start + end) // 2}.jpg",
                )
            )
    write_csv(dest / "boundaries.csv", rows)
    write_csv(dest / "folds.csv", per)
    write_csv(dest / "chapters.csv", labels)
    cls = []
    for i, c in enumerate(TOPICS):
        k = matrix[i].copy()
        k[i] = 0
        cls.append(
            dict(
                label=c,
                seconds=int(matrix[i].sum()),
                predicted=int(matrix[:, i].sum()),
                correct=int(matrix[i, i]),
                f1=float(2 * matrix[i, i] / (matrix[i].sum() + matrix[:, i].sum())),
                confused_with=TOPICS[np.argmax(k)],
                confused_seconds=int(max(k)),
            )
        )
    write_csv(dest / "topic_classes.csv", cls)
    save(dest / "topic_matrix.npz", matrix=matrix)
    print(
        "episodes",
        len(per),
        "chapters",
        len(labels),
        "internal",
        len(rows),
        "same",
        sum(z["same"] for z in rows),
    )


if __name__ == "__main__":
    text_cases()
    if len(sys.argv) > 1:
        prefix = sys.argv[1]
        time_diagnostics(
            ROOT / "joint" / prefix, ROOT / "order" / prefix, ROOT / "diagnostics" / prefix
        )
