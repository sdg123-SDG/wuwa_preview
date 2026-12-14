"""Four-context text, font-region cues, and fold-only kernel classifiers."""

from common import *
from side import extras
from block_model import *
from block_kernel import kernel, predict_ridge, pack
from block_score import report
from concurrent.futures import ProcessPoolExecutor
from scipy import sparse
from threadpoolctl import threadpool_limits
import argparse
from sklearn.preprocessing import StandardScaler


def groups_text(docs):
    def merge(*cols):
        return np.array([" ".join([a[i] for i in cols]) for a in docs], object)

    return dict(
        peer=merge(0, 1),
        neartext=merge(1),
        above=merge(2),
        below=merge(3),
        talk=merge(4, 5),
        panel=merge(6),
    )


def aux_basis(docs, nums, photo, ids):
    vec = {}
    for k, a in groups_text(docs).items():
        vec[k] = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            min_df=3,
            sublinear_tf=True,
            max_features=3500,
            lowercase=False,
            dtype=np.float32,
        ).fit(a[ids])
    return dict(
        vec=vec, nums=StandardScaler().fit(nums[ids]), photo=StandardScaler().fit(photo[ids])
    )


def augment(docs, nums, photo, base):
    out = {}
    for k, a in groups_text(docs).items():
        out[k] = base["vec"][k].transform(a)
    out["photo"] = normalize(np.clip(base["photo"].transform(photo), -4.0, 4.0))
    out["stats"] = normalize(np.clip(base["nums"].transform(nums), -4.0, 4.0))
    return out


BASE = dict(local=1.5, near=1.25, freq=0.5, env=0.68, lex=1.15)
EXTRA = {
    "unadorned": {},
    "photo": dict(photo=0.9),
    "near": dict(peer=0.75, neartext=0.7, above=0.65, below=0.5),
    "talk": dict(talk=1.0, panel=0.65, stats=0.45),
    "context": dict(
        peer=0.62, neartext=0.52, above=0.52, below=0.35, talk=0.85, panel=0.6, stats=0.38
    ),
    "visual": dict(
        peer=0.6,
        neartext=0.55,
        above=0.45,
        below=0.45,
        talk=0.78,
        panel=0.55,
        stats=0.4,
        photo=0.85,
    ),
    "image": dict(
        peer=0.6,
        neartext=0.55,
        above=0.45,
        below=0.45,
        talk=0.78,
        panel=0.55,
        stats=0.4,
        photo=0.62,
        img=1.0,
    ),
    "semantic": dict(peer=0.7, talk=1.15, panel=0.65, above=0.76, stats=0.4),
}


def colstack(m, w):
    return sparse.hstack(
        [sparse.csr_matrix(m[k]) * float(s) for k, s in w.items()], format="csr", dtype="f8"
    )


def fit(job):
    threadpool_limits(limits=1)
    mode, test = job
    train, val = split(test)
    file = ROOT / "rich" / mode / (test + ".npz")
    if file.exists():
        return test, "cached"
    d = aligned(mode)
    docs, num, ph = extras(mode, d)
    ix = np.flatnonzero(np.isin(d["v"], train) & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], [test, val]))
    w = weights(d, ix, 0.5, 0.0)
    y = d["y"][ix]
    basis = Basis(d, ix)
    extra = aux_basis(docs, num, ph, ix)
    m = {k: normalize(a).astype("f4") for k, a in basis.matrix(d).items()}
    m.update(augment(docs, num, ph, extra))
    out = {}
    gram = {}
    idx = np.r_[ix, q]
    for k, x in m.items():
        z = x[idx] @ x[ix].T
        if sparse.issparse(z):
            z = z.toarray()
        gram[k] = (0.48 * z + 0.27 * z * z + 0.25 * np.exp(-3 * (1 - z))).astype("f4")
    for name, more in EXTRA.items():
        weight = dict(BASE, **more)
        X = colstack(m, weight)
        clf = LinearSVC(C=0.65, random_state=SEED, dual=True, max_iter=1300)
        clf.fit(X[ix], y, sample_weight=w)
        out["svm_" + name] = probs(clf, X[q])
        g = pack(gram, {k: a**1.5 for k, a in weight.items()})
        out["krr_" + name] = predict_ridge(g, len(ix), y, w, 0.18)
        out["mix_" + name] = 0.55 * out["svm_" + name] + 0.45 * out["krr_" + name]
    save(file, q=q, train=train, val=val, **out)
    return test, len(ix)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        for m in sys.argv[1:]:
            list(pool.map(fit, [(m, v) for v in VERS]))
            report("rich", m)
