"""Label-free video-level smoothing on held-out class posterior vectors."""

from common import *
from block_score import *
from lexicon import norm
from side import match_ids
from transfer import model_dir
from screen import overlap
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from scipy.ndimage import uniform_filter1d


def temporal(w, B, t, p, ids, sub):
    words = [norm(a) for a in w]
    groups = defaultdict(list)
    for j, s in enumerate(words):
        if len(s) >= 2:
            groups[s].append(j)
    ret = {k: p[ids].copy() for k in ("tracked", "exact", "location", "scene")}
    for row, i in enumerate(ids):
        if sub[i]:
            continue
        pos = np.arange(np.searchsorted(t, t[i] - 8), np.searchsorted(t, t[i] + 8, side="right"))
        o, _ = overlap(B[i : i + 1], B[pos])
        o = o[0]
        coef = np.where(o > 0.60, o**2, 0.0) * np.exp(-np.abs(t[pos] - t[i]) / 4.0)
        ret["tracked"][row] = (coef @ p[pos]) / coef.sum()
        s = words[i]
        if len(s) < 2:
            continue
        j = np.asarray(groups[s])
        ret["exact"][row] = p[j].mean(0)
        same, _ = overlap(B[i : i + 1], B[j])
        jj = j[same[0] > 0.5]
        if len(jj):
            ret["location"][row] = p[jj].mean(0)
        jj = j[np.abs(t[j] - t[i]) <= 75]
        if len(jj):
            ret["scene"][row] = p[jj].mean(0)
    return ret


def run(spec):
    mode, family, test = spec
    file = ROOT / "posterior" / (mode + "_" + family) / (test + ".npz")
    if file.exists():
        return test, "cached"
    train, val = split(test)
    d = aligned(mode)
    q = []
    preds = defaultdict(list)
    g = gold()
    for v in (test, val):
        z = dict(np.load(ROOT / "features" / mode / (v + ".npz")))
        words = read(ROOT / "features" / mode / (v + ".json"))
        with np.load(model_dir(mode, family) / v / (fitname(train) + ".npz")) as u:
            assert tuple(u["train"]) == train and str(u["episode"]) == v
            p = u["links"].astype("f4")
            p /= p.sum(1, keepdims=True)
        ix = np.flatnonzero(d["v"] == v)
        q.extend(ix)
        refs = match_ids(mode, v)
        ids = np.array([refs[j] for j in d["ix"][ix]])
        aligned_p = p[ids]
        post = temporal(words, z["B"], z["t"], p, ids, z["sub"])
        preds["raw"].append(aligned_p)
        for k, r in post.items():
            preds[k + "_soft"].append(0.62 * r + 0.38 * aligned_p)
            preds[k + "_direct"].append(r)
        preds["combined"].append(
            0.37 * aligned_p
            + 0.3 * post["tracked"]
            + 0.18 * post["location"]
            + 0.15 * post["scene"]
        )
    save(file, q=q, train=train, val=val, **{k: np.vstack(v) for k, v in preds.items()})
    return test, len(q)


def report_post(mode, family):
    tag = mode + "_" + family
    dest = ROOT / "posterior" / tag
    g = gold()
    p, v = collect("posterior", tag, include_links=False, feature_mode=mode)
    z = {k: summary(g, v) for k, v in p.items()}
    dump(dest / "scores.json", z)
    dump(dest / "choices.json", v)
    save(dest / "heldout.npz", **p)
    print(tag, [(k, round(m["end"], 4), m["correct"]) for k, m in z.items()], flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for f in sys.argv[2:]:
            list(pool.map(run, [(mode, f, v) for v in VERS]))
            report_post(mode, f)
