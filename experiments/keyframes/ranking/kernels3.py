"""Nonlinear pairwise difference regression: center on the candidate list, solve ridge in a multiview kernel.
Kernel weights and regularizer candidates are fixed for each arm. Select regularizer on validation only.
"""

from datasets3 import *
from seconds3 import hvec, normalize
from scipy.linalg import solve
from scipy.sparse import vstack
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import time

SPECS = {
    "rank": {"gist": 0.85, "brief": 0.15},
    "multi": {"gist": 0.5, "look": 0.2, "card": 0.2, "talk": 0.1},
    "content": {"lean": 0.35, "look": 0.25, "card": 0.28, "talk": 0.12},
    "image": {"look": 0.55, "card": 0.3, "talk": 0.15},
    "rich": {"rich": 0.65, "look": 0.13, "card": 0.18, "talk": 0.04},
    "absolute": {"gist": 0.5, "look": 0.2, "card": 0.2, "talk": 0.1},
}
ADJ = [0.06, 0.24, 1.0, 4.0, 16.0]


def relabel(q):
    n = np.array([len(r["t"]) for r in q])
    return n, np.cumsum(n) - n, np.arange(len(n)).repeat(n)


def center_rows(x, q):
    n, starts, idx = relabel(q)
    m = np.add.reduceat(x, starts, axis=0) / n.astype("f4").reshape((-1,) + (1,) * (x.ndim - 1))
    return x - m[idx]


def centering(K, train, query):
    K = center_rows(K, query)
    return center_rows(K.T, train).T


def framevar(q, mode):
    by = defaultdict(list)
    for r in q:
        by[r["v"]].extend(r["t"])
    assert sum(by.values(), []) == flat(q).tolist()
    blocks = []
    for v, t in by.items():
        if mode == "look":
            with np.load(ROOT / f"seconds/{v}.npz") as z:
                rgb = z["tiny"][t].astype("f4") / 255.0
                Y = rgb.mean(3)
                d = np.diff(Y, axis=2, prepend=Y[:, :, :1])
                e = np.diff(Y, axis=1, prepend=Y[:, :1])
            with np.load(ROOT / f"pixels/{v}.npz") as z:
                hist = np.sqrt(z["hist"][t])
                edge = z["edge"][t].astype("f4")
            s = rgb.reshape(len(t), 9, 2, 16, 2, 3).mean((2, 4))
            y = Y - Y.mean((1, 2), keepdims=True)
            groups = [y, s - 0.48, np.abs(d) + np.abs(e), edge, hist]
            blocks.append(
                np.column_stack([normalize(x.reshape(len(t), -1)) for x in groups])
                / np.sqrt(np.float32(len(groups)))
            )
        else:
            docs = read(UP / f"timeline/isolated/{v}.json")[int(mode == "card")]
            blocks.append(hvec([docs[u] for u in t]))
    return np.vstack(blocks) if mode == "look" else vstack(blocks)


def make_rep(d, part, stats=None):
    if part in ("look", "card", "talk"):
        return framevar(d.q, part), {}
    x = d.matrix(part)[0]
    if stats is None:
        mu = x.mean(0, dtype="f8").astype("f4")
        sd = np.maximum(x.std(0, dtype="f8").astype("f4"), 0.0001)
        stats = {"mean": mu, "sd": sd}
    z = np.clip((x - stats["mean"]) / stats["sd"], -4.0, 4.0)
    return normalize(z), stats


def gram(A, B, part):
    s = A @ B.T
    if hasattr(s, "toarray"):
        s = s.toarray()
    s = s.astype("f4", copy=False)
    w = 1.4 if part in ("talk", "card") else 2.75 if part == "look" else 1.25
    return 0.4 * s + 0.6 * np.exp(w * (s - 1.0))


def raise_gram(train, evals, part):
    A, st = make_rep(train, part)
    K = gram(A, A, part)
    return K, {k: gram(make_rep(e, part, st)[0], A, part) for k, e in evals.items()}, st


def basis(test, part):
    return ROOT / "models/kernel/shared" / test / (part + ".npz")


def memory(q):
    return [{"v": r["v"], "t": r["t"]} for r in q]


def train_case(test, g, matrices, name):
    fit = g["fit"]
    spec = SPECS[name]
    initial = None
    TC = {}
    for part, w in spec.items():
        K, V, s = matrices[part]
        initial = w * K if initial is None else initial + w * K
        for k, z in V.items():
            TC[k] = TC[k] + w * z if k in TC else w * z
        if not basis(test, part).is_file():
            X, _ = make_rep(fit, part, s)
            if hasattr(X, "toarray"):
                save(
                    basis(test, part),
                    shape=X.shape,
                    data=X.data,
                    indices=X.indices,
                    indptr=X.indptr,
                    **s,
                )
            else:
                save(basis(test, part), X=X, **s)
    y = (fit.y > 0).astype("f4")
    centered = name != "absolute"
    if centered:
        initial = centering(initial, fit.q, fit.q)
        y = center_rows(y, fit.q)
        TC = {k: centering(Z, fit.q, g[k].q) for k, Z in TC.items()}
    else:
        y = y - y.mean()
    vals = []
    best = -1.0
    alpha = None
    for c in ADJ:
        K = np.array(initial, order="F", copy=True)
        K[np.diag_indices_from(K)] += c
        a = solve(K, y, assume_a="pos", overwrite_a=True, check_finite=False)
        curr = quality(TC["val"] @ a, g["val"])
        vals.append([c, curr])
        if curr > best:
            alpha = a.copy()
            best = curr
            win = c
    scores = {k: Z @ alpha for k, Z in TC.items()}
    path = modelpath("kernel", name, test)
    save(path / "weights.npz", alpha=alpha)
    dump(path / "groups.json", memory(fit.q))
    output(
        "kernel",
        name,
        test,
        g,
        scores,
        dict(backend="kernel", view="brief", kernel=spec, centered=centered, best=win, params=vals),
    )


def infer_kernel(d, x, dr, spec):
    from scipy.sparse import csr_matrix

    v = d.vs[0]
    K = None
    for part, w in spec["kernel"].items():
        st = dict(np.load(basis(v, part)))
        if "X" in st:
            A = st["X"]
        else:
            A = csr_matrix((st["data"], st["indices"], st["indptr"]), shape=tuple(st["shape"]))
        B, _ = make_rep(d, part, st)
        P = gram(B, A, part)
        K = w * P if K is None else K + w * P
    if spec["centered"]:
        K = centering(K, read(dr / "groups.json"), d.q)
    return (K @ np.load(dr / "weights.npz")["alpha"]).astype("f4")


def worker(job):
    test, names = job
    ts = time.monotonic()
    with threadpool_limits(limits=2):
        g = fold(test)
        dv = {k: a for k, a in g.items() if k != "fit"}
        todo = sorted(set(i for m in names for i in SPECS[m]))
        cache = {k: raise_gram(g["fit"], dv, k) for k in todo}
        for name in names:
            train_case(test, g, cache, name)
            print(test, name, round(time.monotonic() - ts, 2), flush=True)
    return test


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=list(SPECS))
    p.add_argument("--jobs", type=int, default=6)
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        print(list(pool.map(worker, [(v, args.names) for v in VERS])))
