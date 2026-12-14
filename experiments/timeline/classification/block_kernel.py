"""Classifier and kernel ablation on reviewed OCR. No test or validation inputs in training statistics."""

from common import *
from block_model import *
from block_score import report
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache


def normalize_repr(m, kind):
    from sklearn.preprocessing import normalize

    vectors = {k: normalize(x).astype("f4") for k, x in m.items()}
    w = dict(local=1.5, near=1.25, freq=0.5, env=0.68, lex=1.15, img=1.15)
    if kind == "light":
        w["img"] = 0
    if kind == "layout":
        w.update(near=1.9, env=0.75, lex=0.72, img=0.85)
    if kind == "key":
        w.update(local=1.85, lex=0.75, env=0.55, img=0.6)
    return np.column_stack([vectors[k] * weight for k, weight in w.items() if weight])


def kernel(m, ids, q):
    K = {}
    r = {}
    for k, u in m.items():
        x = normalize(u[ids])
        z = normalize(u[q])
        joint = np.vstack((x, z))
        prod = (joint @ x.T).clip(-1, 1)
        # Additive linear + low-degree polynomial + Gaussian on normalized groups.
        K[k] = 0.48 * prod + 0.27 * prod**2 + 0.25 * np.exp(-3.0 * (1 - prod))
        r[k] = prod
    return K, r


def pack(m, w):
    return sum(weight * m[k] for k, weight in w.items()) / sum(w.values())


def predict_ridge(K, n, y, weight, alpha):
    gram = K[:n].astype("f8")
    gram.flat[:: n + 1] += alpha / weight
    coef = solve(gram, np.eye(C)[y], assume_a="pos", check_finite=False)
    z = K[n:] @ coef
    z[:, np.bincount(y, minlength=C) == 0] = -10.0
    return softmax(5 * z, axis=1).astype("f4")


def predict_svc(K, n, y, w, c):
    clf = SVC(
        C=c, kernel="precomputed", cache_size=500, decision_function_shape="ovr", break_ties=True
    )
    clf.fit(K[:n], y, sample_weight=w)
    score = clf.decision_function(K[n:])
    q = np.zeros((len(score), C), "f4")
    q[:, clf.classes_] = softmax(score, axis=1)
    return q


def worker(job):
    threadpool_limits(limits=1)
    mode, test, level = job
    train, val = split(test)
    path = ROOT / "kernels" / mode / (test + ".npz")
    if path.exists():
        return test, "cached"
    d = aligned(mode)
    allowed = np.isin(d["v"], train)
    ix = np.flatnonzero(allowed & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], [test, val]))
    y = d["y"][ix]
    w = weights(d, ix, 0.5, 0.0)
    basis = Basis(d, np.flatnonzero(allowed))
    m = basis.matrix(d)
    out = {}

    def linear(name, x, wt=w, penalty=0.65):
        clf = LinearSVC(C=penalty, random_state=SEED, max_iter=1700, dual="auto")
        clf.fit(x[ix], y, sample_weight=wt)
        out[name] = probs(clf, x[q])

    for f in ("time", "image"):
        linear("svm_" + f, stack(m, f))
    # Repeat with every transform, including IDF, fitted on individually reviewed training data only.
    m = Basis(d, ix).matrix(d)
    for f in ("time", "image"):
        x = stack(m, f)
        linear("strict_" + f, x)
        linear("svmreg_" + f, x, weights(d, ix, 0.7, 0.0), 0.13)
        if level == "full":
            linear("svmhi_" + f, x, w, 2.0)
    for kind in ("light", "equal", "layout", "key"):
        linear("norm_" + kind, normalize_repr(m, kind))
    if level == "full":
        for kind in ("time", "image"):
            X = normalize_repr(m, "equal" if kind == "image" else "light")
            out["nn_" + kind] = network(X[ix], y, w, X[q], SEED)
    kernels, cosines = kernel(m, ix, q)
    for kind in ("time", "image", "ctx"):
        mc = dict(local=2.0, near=1.5, lex=1.45, freq=0.58, env=0.72)
        if kind == "image":
            mc.update(img=1.6)
        if kind == "ctx":
            mc.update(img=0.75, near=2.0, local=2.5, lex=0.5)
        gram = pack(kernels, mc)
        out["ridge_" + kind] = predict_ridge(gram, len(ix), y, w, 0.18)
        out["kreg_" + kind] = predict_ridge(gram, len(ix), y, w, 0.66)
        if level == "full":
            out["poly_" + kind] = predict_svc(gram, len(ix), y, w, 7.0)
        out["linridge_" + kind] = predict_ridge(pack(cosines, mc), len(ix), y, w, 0.32)
    for f in ("time", "image"):
        out["fused_" + f] = np.mean(
            [out[k + "_" + f] for k in ("strict", "svmreg", "ridge", "kreg")], 0
        )
    out["joint"] = np.mean(
        [
            out[k]
            for k in ("strict_time", "strict_image", "norm_equal", "ridge_image", "ridge_time")
        ],
        0,
    )
    save(path, q=q, train=train, val=val, **out)
    return test, len(ix)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+")
    p.add_argument("--level", default="fast")
    p.add_argument("--jobs", type=int, default=9)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for m in a.modes:
            list(pool.map(worker, [(m, v, a.level) for v in VERS]))
            report("kernels", m)
