"""Optional whole-episode references. The feature extractor never reads a target category."""

import strict_replay
from common import *
from collections import defaultdict, Counter
from lexicon import norm
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from block_model import Basis, weights, probs, aligned, apply_links
from block_score import summary, collect, delta
from formats import flags, resolve
from sweep import matrix, normalized
from scipy import sparse
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from sklearn.metrics import f1_score

MODE = "isolated"
OUT = ROOT / "mentions" / MODE


def process(v):
    threadpool_limits(limits=1)
    f = OUT / "reference" / (v + ".npz")
    if f.exists():
        return
    src = ROOT / "features" / MODE
    d = dict(np.load(src / (v + ".npz")))
    words = [norm(w) for w in read(src / (v + ".json"))]
    t = d["t"]
    N = len(d["scr"])
    n = len(t)
    pos = d["local"]
    sub = d["sub"]
    aud = [[] for j in range(N)]
    mention = defaultdict(list)
    panels = defaultdict(list)
    frames = [[] for j in range(N)]
    # Retain the complete unlabeled episode, including frames with no annotated boxes.
    for i, w in enumerate(words):
        if not w or pos[i, 10] < 0.5:
            continue
        if sub[i]:
            aud[t[i]].append(w)
            for a in set(w[k : k + 2] for k in range(len(w) - 1)):
                mention[a].append(i)
        else:
            panels[w].append(i)
            frames[t[i]].append(i)
    pointer = {}
    fields = []
    stats = []
    raw = []
    for w in dict.fromkeys(words):
        pointer[w] = len(fields)
        p = np.asarray(panels.get(w, ()), dtype=int)
        q = (
            np.array([i for i in mention.get(w[:2], ()) if w in words[i]], int)
            if len(w) > 1
            else np.array([], int)
        )
        pframes = t[p]
        qt = t[q]

        def groups(ids):
            return (
                np.unique(ids)[np.r_[True, np.diff(np.unique(ids)) > 12]]
                if len(ids)
                else np.array([], int)
            )

        pgroup = groups(pframes)
        qgroup = groups(qt)
        loc = np.zeros(18, "f4")
        if len(p):
            vals = pos[p][:, [4, 5, 6, 7, 10, 11]]
            loc = np.concatenate([vals.mean(0), vals.std(0), vals.max(0)])
        precede = []
        follow = []
        around = []
        for j in q:
            a, b = words[j].split(w, 1)
            precede.append(a[-6:] or "句首")
            follow.append(b[:6] or "句尾")
        for a in qgroup[:25]:
            around.extend(
                s.replace(w, "") for k in range(max(a - 3, 0), min(a + 5, N)) for s in aud[k]
            )
        count = np.array(
            [len(p), len(q), len(pgroup), len(qgroup), len(set(precede)), len(set(follow)), len(w)]
        )
        signs = np.array(
            [
                bool(len(p)),
                bool(len(q)),
                len(pgroup) > 1,
                len(qgroup) > 1,
                len(p) > len(q),
                len(p) > 0 and len(q) > 0,
            ]
        )
        dense = np.r_[np.log1p(count), signs, loc]
        probes = []
        for a, flags in (
            (pframes, d["scr"]),
            (qt, d["scr"]),
            (qt, d["talk"]),
            (pframes, d["talk"]),
        ):
            probes.extend((flags[a].mean(0), flags[a].max(0))) if len(a) else probes.extend(
                (np.zeros(35), np.zeros(35))
            )
        fields.append(np.concatenate(probes))
        stats.append(dense)
        text = lambda items: " ".join(dict.fromkeys(items))[:500]
        raw.append((text(precede), text(follow), text(around)))
    ids = np.asarray([pointer[w] for w in words], int)
    near = []
    left = []
    right = []
    for j, w in enumerate(words):
        a = t[j]
        p = pos[j]
        best = []
        u = []
        g = []
        for i in frames[a]:
            if i == j or w == words[i]:
                continue
            x = pos[i]
            dy = x[5] - p[5]
            dx = x[4] - p[4]
            dist = np.hypot(dx, dy)
            if abs(dy) < 0.035 or min(abs(x[0] - p[0]), abs(x[2] - p[2]), abs(dx)) < 0.055:
                (u if dy < -0.03 or (abs(dy) <= 0.03 and dx < 0) else g).append((dist, words[i]))
            best.append((dist, words[i]))
        nearby = lambda p: " ".join(item for _, item in sorted(p)[:3])[:140]
        near.append(nearby(best))
        left.append(nearby(u))
        right.append(nearby(g))
    # Save a dictionary and row pointers to avoid duplicating identical text.
    save(f, ptr=ids, t=t, scope=np.array(fields, "f4"), stats=np.array(stats, "f4"))
    dump(f.with_suffix(".json"), dict(raw=raw, near=near, left=left, right=right))
    return v, n, len(raw)


def features(d):
    from side import match_ids

    rows = []
    h = []
    stats = []
    docs = []
    for v in VERS:
        f = OUT / "reference" / (v + ".npz")
        a = dict(np.load(f))
        r = read(f.with_suffix(".json"))
        ids = match_ids(MODE, v)
        j = np.array(list(ids.values()))
        rows.extend(ids)
        p = a["ptr"][j]
        h.append(a["scope"][p])
        stats.append(a["stats"][p])
        docs.extend(
            [(*r["raw"][b], r["near"][i], r["left"][i], r["right"][i]) for b, i in zip(p, j)]
        )
    assert np.array_equal(rows, d["ix"])
    return np.vstack(h), np.vstack(stats), np.asarray(docs, object)


CHOICES = {
    "context": {},
    "mention_rates": {"stat": 0.6},
    "mentioned_by": {"quote": 0.7, "around": 0.55},
    "common_layout": {"panel": 0.65, "speak": 0.55, "stat": 0.4},
    "neighbor_text": {"near": 0.68, "left": 0.60, "right": 0.45},
    "references": {"stat": 0.4, "quote": 0.50, "around": 0.4, "speak": 0.5, "panel": 0.6},
    "all": {
        "stat": 0.4,
        "quote": 0.50,
        "around": 0.4,
        "speak": 0.5,
        "panel": 0.6,
        "near": 0.64,
        "left": 0.55,
        "right": 0.35,
    },
}


def fit(v):
    threadpool_limits(limits=1)
    d = aligned(MODE)
    tr, val = split(v)
    train = np.flatnonzero(np.isin(d["v"], tr) & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], [v, val]))
    h, s, doc = features(d)
    basis = Basis(d, train)
    basis.scale.pop("img")
    base = matrix(normalized(d, basis), "context")

    def scale(x):
        sd = x[train].std(0).clip(0.008)
        return sparse.csr_matrix(
            normalize(np.clip((x - x[train].mean(0)) / sd, -3.0, 3.0)), dtype="f8"
        )

    z = dict(
        stat=scale(s),
        panel=scale(np.column_stack([h[:, :70], h[:, 210:]])),
        speak=scale(h[:, 70:210]),
    )

    def grams(col):
        t = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            lowercase=False,
            min_df=2,
            max_features=2600,
            sublinear_tf=True,
        )
        if sum(bool(a) for a in col[train]) < 2:
            return sparse.csr_matrix((len(col), 1))
        t.fit(col[train])
        return t.transform(col)

    z["quote"] = normalize(sparse.hstack([grams(doc[:, 0]), grams(doc[:, 1])], format="csr"))
    for j, k in enumerate(("around", "near", "left", "right"), start=2):
        z[k] = grams(doc[:, j])
    tag, label = flags(d)
    w = weights(d, train, 0.5, 0.0)
    out = {}
    existing = np.load(ROOT / "graph" / MODE / (v + ".npz"))
    assert np.array_equal(q, existing["q"])
    for key, features1 in CHOICES.items():
        x = sparse.hstack([base] + [z[k] * r for k, r in features1.items()], format="csr")
        clf = LinearSVC(C=0.65, max_iter=4500, dual=True, random_state=SEED)
        clf.fit(x[train], d["y"][train], sample_weight=w)
        pred = resolve(apply_links(probs(clf, x[q]), d["links"][q]), tag[q], label[q], "counts")
        out[key] = pred
        out["combined_" + key] = 0.5 * (pred + existing["mean"])
    assert np.allclose(out["combined_context"], existing["mixed"], atol=1.0e-6)
    save(OUT / (v + ".npz"), train=tr, val=val, q=q, **out)
    return v, len(q)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        print(list(pool.map(process, VERS)), flush=True)
        print(list(pool.map(fit, VERS)), flush=True)
    g = gold()
    pred, choice = collect("mentions", MODE, include_links=False)
    out = {k: summary(g, p) for k, p in pred.items()}
    assert out["combined_context"]["correct"] == 1684
    for k, m in out.items():
        print(k, round(m["end"], 5), m["correct"])
    save(OUT / "heldout.npz", **pred)
    dump(OUT / "scores.json", out)
    dump(OUT / "choice.json", choice)
    dump(
        OUT / "changes.json",
        {
            k: delta(
                g,
                pred[
                    "combined_context"
                    if k.startswith("combined") or k == "validation"
                    else "context"
                ],
                p,
            )
            for k, p in pred.items()
        },
    )
