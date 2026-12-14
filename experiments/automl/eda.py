"""Recount the frozen data underlying the report. No training or label writes."""

from pathlib import Path
import sys, os, collections, json, csv, gzip
from collections import Counter
import numpy as np
from scipy.stats import spearmanr, skew

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "keyframes_20261212"), str(ROOT / "progressive_20261212")]
from base3 import read, refs, TOPICS, CLASSES, VERS, UP, layout
from common import gold
from episode_score import annotations, cutscore, topic_score
from deployed3 import evaluate_auto
from metrics3 import hdist, h

g = gold()
data = {}
ac = collections.defaultdict(list)
delta = Counter()
empty = Counter()
total_s = 0
chap = []
allc = []
ocr = Counter()
distribution = []
cm = np.zeros((13, 13), int)


def convert(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def stat(u):
    return dict(
        n=len(u),
        mean=np.mean(u),
        q=np.percentile(u, [0, 10, 25, 50, 75, 90, 95, 100]),
        skew=skew(u, bias=False),
    )


def txtstats(u):
    return dict(
        n=len(u),
        blank=sum(not s for s in u),
        unique=len(set(u) - {""}),
        repeat=sum(bool(a) and a == b for a, b in zip(u, u[1:])),
    )


for v in VERS:
    p = UP / "deliver" / ("v" + v)
    man = read(p / "manifest.json")
    x, bd = annotations(v)
    n = len(x)
    total_s += n
    test = refs(v)
    y = read(p / "chapters.json")
    ordc = read(ROOT / f"keyframes_20261212/ordered/v{v}/chapters.json")
    z = np.load(p / "seconds.npz")
    yp = z["topic"].astype(int)
    assert (np.asarray([d["start"] for d in test]) == np.r_[0, bd]).all() and len(yp) == n
    assert len(ordc) == len(y) and all(
        o["seconds"] and o["topic"] == m["topic"] and o["start"] == m["start"]
        for o, m in zip(ordc, y)
    )
    assert len(set(t for o in ordc for t in o["seconds"])) == sum(len(o["seconds"]) for o in ordc)
    np.add.at(cm, (x, yp), 1)
    tr = read(UP / f"chars/isolated/{v}/spec.json")
    tags = read(UP / f"timeline/isolated/{v}.json")
    sub, words = tags
    both = Counter(str(int(bool(t))) + str(int(bool(w))) for t, w in zip(sub, words))
    nb = []
    conf = []
    with gzip.open(p / "blocks.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            item = json.loads(line)
            assert item["second"] == i
            nb.append(len(item["blocks"]))
            conf.extend([b["recognition_score"] for b in item["blocks"]])
            for b in item["blocks"]:
                ocr[b["layout"]] += 1
    assert len(nb) == n and sum(nb) == man["n_blocks"]
    assert np.isfinite(conf).all()
    distribution.extend(nb)
    for r in test:
        a, b = r["start"], r["end"]
        topic = TOPICS[x[a]]
        assert np.all(x[a:b] == x[a])
        row = [
            a,
            b,
            int(x[a]),
            r["status"],
            sum(np.array(r["g"]) > 0),
            len(r["t"]),
            sum(nb[a:b]),
            sum(bool(s) for s in sub[a:b]),
            sum(bool(s) for s in words[a:b]),
        ]
        delta.update([b - a])
        ac[v].append(row)
        allc.append(row)
        if topic != "待机倒计时":
            chap.append(row)
    tg = layout(v, "many_auto")
    picked = [c["seconds"] for c in ordc]
    accuracy = evaluate_auto(v, tg, picked)
    e = [(i, j) for s in picked for i in s for j in s if i < j]
    dup = sum(hdist(h(v)[i], h(v)[j]) < 12 for i, j in e)
    f = (g["v"] == v) & (g["src"] != "bulk")
    gh = [int(np.sum(f & (g["label"] == l))) for l in range(17)]
    data[v] = dict(
        ref=ac[v],
        pred=[
            [item["start"], item["end_exclusive"], item["topic_id"], item["seconds"]]
            for item in ordc
        ],
        seconds=n,
        classes=gh,
        blocks=int(sum(f)),
        frames=len(set(g["t"][f])),
        nblocks=sum(nb),
        nb0=nb.count(0),
        tr=tr,
        cfg=[man["decoder"], man["boundary_policy"]],
        conf=np.percentile(conf, [0, 25, 50, 75, 100]),
        subs=txtstats(sub),
        panels=txtstats(words),
        both=both,
        match=accuracy,
        pairs=len(e),
        dup=dup,
        cuts=cutscore(v, [c["start"] for c in ordc][1:]),
        topic=topic_score(v, yp),
    )
    empty.update(both)
arr = np.array([a[:3] + a[4:] for a in chap], int)
dur = arr[:, 1] - arr[:, 0]
pos = arr[:, 3] > 0
counts = Counter(int(x) for x in dur)
out = dict(
    versions=data,
    topics=TOPICS,
    classes=CLASSES,
    confusion=cm,
    ocr=ocr,
    nb=stat(distribution),
    states=empty,
    total_s=total_s,
    active=stat(dur),
    dur=stat([a[1] - a[0] for a in allc]),
    by_topic=[
        dict(
            name=TOPICS[t],
            n=sum(a[2] == t for a in allc),
            sec=sum(b - a for a, b, c, *_ in allc if c == t),
            same=sum(r[2] == s[2] == t for v in VERS for r, s in zip(ac[v], ac[v][1:])),
        )
        for t in range(13)
    ],
    corr=dict(
        duration_vs_candidates=spearmanr(dur, arr[:, 4]).statistic,
        positive_n=pos.sum(),
        duration_vs_pos=spearmanr(dur[pos], arr[pos, 3]).statistic,
        pos_vs_dens=spearmanr(arr[pos, 3], arr[pos, 5] / dur[pos]).statistic,
        duration_vs_candidates_positives=spearmanr(dur[pos], arr[pos, 4]).statistic,
        dur_vs_ocr=spearmanr(dur, arr[:, 5]).statistic,
        density_vs_pos_all=spearmanr(arr[:, 3], arr[:, 5] / dur).statistic,
    ),
)
assert sum(t["same"] for t in out["by_topic"]) == 327 and len(chap) == 489 and total_s == 34315
assert sum(z["match"]["proposed"] for z in data.values()) == 1014
assert sum(z["match"]["recovered"] for z in data.values()) == 363
assert sum(z["dup"] for z in data.values()) == 20
(HERE / "eda.json").write_text(json.dumps(out, ensure_ascii=False, default=convert))
print(
    json.dumps(
        {k: v for k, v in out.items() if k not in ["versions", "classes", "topics", "confusion"]},
        ensure_ascii=False,
        default=convert,
    )
)
print(
    "Manual/auto grouping metrics",
    np.mean([z["topic"]["F"] for z in data.values()]),
    np.mean([z["match"]["n3"] for z in data.values()]),
)
