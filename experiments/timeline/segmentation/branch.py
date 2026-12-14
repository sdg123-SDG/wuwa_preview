"""Episode-excluded supervised kernel predictors on offline OCR, vision, audio, and program position.
No role predictions are used inside this branch. Hash and Gram matrices contain only per-episode, label-free transforms.
"""

from common import *
from timebase import window, nov
from episode_score import topic_score, annotations, summary, NUM
from scipy.special import softmax
from scipy.linalg import solve
from scipy.interpolate import interp1d
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import argparse

STEP = 5
FAMILIES = {
    "lens": dict(img=2.2, av=0.6, cues=1.3, sub=2.7, scr=1.8, pos=0.36, layout=0.36),
    "content": dict(img=2.2, av=0.6, cues=1.3, sub=2.7, scr=1.8, layout=0.36),
    "lite": dict(av=1.0, cues=1.3, sub=3.0, scr=2.2, pos=0.4, layout=0.55),
    "plain": dict(av=1.0, cues=1.3, sub=3.0, scr=2.2, pos=0.4),
    "caption": dict(sub=1.0, scr=0.85),
    "pictures": dict(img=2.2, av=0.55, pos=0.3),
}


def folder(mode):
    return ROOT / "branch" / mode


def grids(n):
    # Fixed sampling independent of annotation time. Start at frame 1 and include both sides by interpolation.
    return np.arange(1, n, STEP)


def dense_group(x, t, radii, center=False):
    if center:
        x = x - x.mean(0)
    x = normalize(x)
    return np.column_stack([normalize(window(x, r)[t] if r else x[t]) for r in radii]) / np.sqrt(
        np.float32(len(radii))
    )


def word_vectors(strings, t, r):
    v = HashingVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        lowercase=False,
        n_features=1 << 17,
        binary=True,
        alternate_sign=False,
        dtype=np.float32,
        norm=None,
    )
    # Duplicates within each sliding document are compressed nonlinearly.
    m = v.transform(strings)
    idx = [np.arange(max(i - r, 0), min(i + r + 1, len(strings))) for i in t]
    ci = np.concatenate(idx)
    ri = np.repeat(np.arange(len(t)), [len(a) for a in idx])
    op = sparse.csr_matrix((np.ones(len(ci), "f4"), (ri, ci)), shape=(len(t), len(strings)))
    u = (op @ m).tocsr()
    u.data = np.log1p(u.data)
    return normalize(u)


def episode(mode, v):
    z = dict(np.load(ROOT / "timeline" / mode / f"{v}.npz"))
    talk, screen = read(ROOT / "timeline" / mode / f"{v}.json")
    n = len(talk)
    t = grids(n)
    with np.load(PREP / f"v{v}.npz") as a:
        x = a["x"]
    im = visual_input(v, n).astype("f4")
    out = {}
    out["img"] = dense_group(im, t, (2, 10, 27), True)
    out["av"] = (
        np.column_stack([dense_group(a, t, (5, 21), True) for a in [x[:, :180], x[:, 540:591]]])
        * 0.70710678
    )
    out["cues"] = dense_group(z["cues"], t, (5, 18, 38))
    out["layout"] = dense_group(np.column_stack((z["basic"], z["layout"])), t, (3, 14), True)
    out["pos"] = z["clock"][t]
    out["sub"] = sparse.hstack(
        [word_vectors(talk, t, r) for r in (7, 23, 42)], format="csr"
    ) / np.sqrt(np.float32(3))
    out["scr"] = sparse.hstack(
        [word_vectors(screen, t, r) for r in (4, 17, 38)], format="csr"
    ) / np.sqrt(np.float32(3))
    return out


def prepare(mode):
    root = folder(mode)
    root.mkdir(exist_ok=True, parents=True)
    if (root / "index.json").is_file():
        return
    d = {v: episode(mode, v) for v in VERS}
    beg = 0
    index = {}
    for v in VERS:
        n = len(d[v]["img"])
        index[v] = [beg, beg + n]
        beg += n
    for key in d[VERS[0]]:
        path = root / (key + ".npy")
        # All commensurable comparisons use identical features for the same time.
        if path.exists():
            continue
        pieces = [z[key] for z in d.values()]
        if sparse.issparse(pieces[0]):
            u = sparse.vstack(pieces, format="csr")
            gram = np.empty((beg, beg), "f4")
            for start in range(0, beg, 384):
                gram[start : start + 384] = (u[start : start + 384] @ u.T).toarray()
        elif key == "pos":
            p = np.concatenate(pieces)
            d2 = sum((p[:, i, None] - p[None, :, i]) ** 2 for i in [0, 2, 4, 5, 6, 7])
            gram = 0.65 * np.exp(-8 * d2) + 0.35 * np.exp(-60 * d2)
        else:
            a = np.concatenate(pieces).astype("f4")
            gram = a @ a.T
        assert np.isfinite(gram).all() and np.allclose(gram, gram.T, atol=1e-4)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as p:
            np.save(p, gram)
        tmp.replace(path)
        print(mode, key, gram.shape, float(gram.mean()), flush=True)
    dump(root / "index.json", index)


def data_indices(index, episodes):
    return np.concatenate([np.arange(*index[v]) for v in episodes])


def matrices(mode, kind):
    root = folder(mode)
    matrices = {k: np.load(root / (k + ".npy"), mmap_mode="r") for k in FAMILIES[kind]}
    return matrices


def gram_block(m, w, rows, cols):
    out = np.zeros((len(rows), len(cols)), np.float32)
    select = np.ix_(rows, cols)
    for k, v in w.items():
        z = m[k][select]
        if k in ("av", "img", "cues", "layout"):
            z = 0.56 * z + 0.34 * z * z + 0.10 * z * z * z
        out += v * z
    return out / np.float32(sum(w.values()))


def predict(job):
    threadpool_limits(limits=2)
    mode, kind, tr, tg = job
    root = folder(mode)
    dest = root / kind
    name = fitname(tr)
    where = dest / (name + ".npz")
    if where.is_file():
        return name, "cached"
    ix = read(root / "index.json")
    a = data_indices(ix, tr)
    q = data_indices(ix, tg)
    assert not set(tr) & set(tg)
    y = []
    wt = []
    for v in tr:
        labels, b = annotations(v)
        t = grids(len(labels))
        y.append(window(np.eye(NUM, dtype="f4")[labels], 2)[t])
        # Downweight training instants within 4 s of a category switch.
        sw = np.flatnonzero(np.diff(labels)) + 1
        wt.append(np.where(np.min(np.abs(t[:, None] - sw), axis=1) <= 4, 0.4, 1.0))
    y = np.concatenate(y)
    wt = np.concatenate(wt)
    masses = y.sum(0)
    wt = wt * (y @ (np.median(masses) / np.maximum(1.0, masses)) ** 0.3)
    m = matrices(mode, kind)
    K = gram_block(m, FAMILIES[kind], a, a)
    K.flat[:: len(a) + 1] += 0.4 / wt
    coef = solve(K, y, assume_a="pos", overwrite_a=True, check_finite=False)
    p = gram_block(m, FAMILIES[kind], q, a) @ coef
    save(where, train=tr, targets=tg, output=p, coef=coef)
    return name, p.shape


def proba(mode, v, tr, kind):
    ix = read(folder(mode) / "index.json")
    allowed = tuple(s for s in tr if s != v)
    p = folder(mode) / kind / (fitname(allowed) + ".npz")
    with np.load(p) as z:
        assert tuple(z["train"]) == allowed and v not in allowed and v in z["targets"]
        tg = z["targets"].tolist()
        start = sum(ix[q][1] - ix[q][0] for q in tg[: tg.index(v)])
        z0 = z["output"][start : start + ix[v][1] - ix[v][0]]
    n = read(PREP / f"v{v}.json")["seconds"]
    f = interp1d(
        grids(n), z0, axis=0, kind="linear", bounds_error=False, fill_value=(z0[0], z0[-1])
    )
    return softmax(7.0 * f(np.arange(n)).astype("f4"), axis=1)


def stack_for(mode, v, tr, kind):
    p = proba(mode, v, tr, kind)
    change = nov(p, (3, 10, 18))
    return np.column_stack((p, window(p, 6), np.log(np.maximum(0.001, p)), change[:, ::5])).astype(
        "f4"
    )


def run(mode, kind, jobs, outer=False):
    j = [(mode, kind, tr, tg) for tr, tg in groups().items() if len(tr) == 7 or not outer]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, r in enumerate(pool.map(predict, j)):
            if i % 20 == 0:
                print(kind, i + 1, r, flush=True)
    rows = {v: topic_score(v, proba(mode, v, split(v)[0], kind).argmax(1)) for v in VERS}
    dump(
        folder(mode) / kind / "report.json",
        dict(metrics=summary(rows), folds=rows, outer=outer, fits=len(j)),
        True,
    )
    print(kind, summary(rows), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode")
    a.add_argument("kinds", nargs="+")
    a.add_argument("--outer", action="store_true")
    a.add_argument("--jobs", type=int, default=5)
    args = a.parse_args()
    prepare(args.mode)
    for k in args.kinds:
        run(args.mode, k, args.jobs, args.outer)
