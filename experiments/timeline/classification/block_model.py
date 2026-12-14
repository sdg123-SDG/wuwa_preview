"""Small supervised classifiers. All vectorizer and scaling statistics are training-only."""

import warnings
from collections import Counter
import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import LinearSVC
from lightgbm import LGBMClassifier
from common import *
from lexicon import norm

C = len(CLASSES)


def aligned(mode):
    folder = ROOT / "features" / mode
    g = gold()
    d = dict(np.load(folder / "aligned.npz"))
    ix = d["ix"]
    d.update(
        words=np.asarray(read(folder / "aligned.json")),
        v=g["v"][ix],
        src=g["src"][ix],
        y=g["label"][ix],
    )
    return d


def apply_links(p, h, rate=0.8):
    out = p.copy()
    i = np.flatnonzero(h >= 0)
    out[i] *= 1 - rate
    out[i, h[i]] += rate
    return out


def probs(model, x):
    p = np.zeros((x.shape[0], C), np.float32)
    if isinstance(model, LGBMClassifier):
        p[:, model.classes_] = model.booster_.predict(x, num_threads=1)
    elif isinstance(model, LinearSVC):
        p[:, model.classes_] = softmax(3 * model.decision_function(x), axis=1)
    else:
        p[:, model.classes_] = model.predict_proba(x)
    return p


def subset(d, ix):
    return {k: d[k][ix] for k in ("words", "local", "near", "lex", "freq", "env", "img", "links")}


def weights(d, ix, power=0.5, bulk=0.5):
    counts = np.bincount(d["y"][ix], minlength=C)
    mult = (np.median(counts[counts > 0]) / np.maximum(1, counts)) ** power
    return np.clip(mult, 0.14, 5)[d["y"][ix]] * np.where(d["src"][ix] == "bulk", bulk, 1.0)


class Basis:
    def __init__(self, d, ix):
        self.txt = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            min_df=2,
            max_features=1500,
            lowercase=True,
            sublinear_tf=True,
            dtype=np.float64,
        ).fit(d["words"][ix])
        self.scale = {}
        for k in ("local", "near", "freq", "env", "img"):
            x = d[k][ix]
            sd = x.std(0)
            self.scale[k] = (x.mean(0), np.where(sd > 1e-5, sd, 1.0))

    def matrix(self, d):
        m = {"lex": self.txt.transform(d["words"]).toarray()}
        for k, (a, b) in self.scale.items():
            x = (d[k] - a) / b
            m[k] = np.clip(x, -3, 3).astype("f4") / np.sqrt(np.float32(x.shape[1]))
        return m


def stack(m, family, net=False):
    target = {
        "char": ("lex",),
        "self": ("local", "lex"),
        "screen": ("local", "lex", "near"),
        "time": ("local", "lex", "near", "freq", "env"),
        "image": ("local", "lex", "near", "freq", "env", "img"),
        "light": ("local", "near", "freq", "env"),
        "crop": ("local", "near", "freq", "env", "img"),
    }[family]
    w = {"local": 1.55, "lex": 1.15, "near": 0.86, "freq": 0.6, "env": 0.7, "img": 1.35}
    return np.ascontiguousarray(np.column_stack([m[k] * w[k] for k in target]), dtype="f4")


def treeinput(d, m, setting):
    if setting == "self":
        return np.column_stack((m["lex"][:, :], d["local"]))
    if setting == "screen":
        return np.column_stack((m["lex"], d["local"], d["near"]))
    return np.column_stack((m["lex"], d["local"], d["near"], d["freq"], d["env"]))


def network(x, y, wt, probe, seed, epochs=46):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Dropout(0.1),
        nn.Linear(x.shape[1], 144),
        nn.LayerNorm(144),
        nn.GELU(),
        nn.Dropout(0.34),
        nn.Linear(144, 80),
        nn.LayerNorm(80),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(80, C),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.0035, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0004)
    X = torch.as_tensor(x)
    W = torch.as_tensor(wt, dtype=torch.float32)
    Y = torch.as_tensor(y)
    Z = torch.as_tensor(probe)
    seen = torch.bincount(Y, minlength=C) > 0
    preds = []
    for ep in range(epochs):
        model.train()
        for ids in torch.randperm(len(y)).split(160):
            f = model(X[ids]).masked_fill(~seen[None, :], -1e4)
            loss = (nn.functional.cross_entropy(f, Y[ids], reduction="none") * W[ids]).sum() / W[
                ids
            ].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        if ep in (13, 28, epochs - 1):
            model.eval()
            with torch.no_grad():
                preds.append(model(Z).masked_fill(~seen[None, :], -1e4).softmax(-1).numpy())
    return np.mean(preds, axis=0)


def train_survey(spec):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    threadpool_limits(limits=1)
    mode, test = spec
    train, val = split(test)
    path = ROOT / "block_runs" / mode / (test + ".npz")
    if path.exists():
        return mode, test, "cached"
    d = aligned(mode)
    ix = np.flatnonzero(np.isin(d["v"], train))
    q = np.flatnonzero(np.isin(d["v"], [test, val]))
    y = d["y"][ix]
    w = weights(d, ix)
    basis = Basis(d, ix)
    m = basis.matrix(d)
    out = {}

    def fit(name, model, x, ids=ix, wt=w):
        model.fit(x[ids], d["y"][ids], sample_weight=wt)
        out[name] = probs(model, x[q])

    for family in ("char", "self", "screen", "time", "image"):
        x = stack(m, family)
        fit("svc_" + family, LinearSVC(C=0.9, max_iter=1500, dual="auto", random_state=SEED), x)
        if family in ("time", "image"):
            for desc, exponent, bulk in (
                ("balanced", 0.82, 0.5),
                ("none", 0.0, 0.5),
                ("explicit", 0.5, 0.0),
            ):
                j = ix[d["src"][ix] != "bulk"] if not bulk else ix
                fit(
                    "svc_" + family + "_" + desc,
                    LinearSVC(C=0.65, max_iter=1500, dual="auto", random_state=SEED),
                    x,
                    j,
                    weights(d, j, exponent, bulk),
                )
        if family in ("self", "screen", "time", "image"):
            out["mlp_" + family] = network(x[ix], y, w, x[q], SEED)
        if family in ("self", "screen", "time"):
            u = treeinput(d, m, family)
            fit(
                "gbm_" + family,
                LGBMClassifier(
                    n_estimators=94,
                    num_leaves=14,
                    max_depth=6,
                    min_child_samples=7,
                    learning_rate=0.06,
                    subsample=0.95,
                    subsample_freq=1,
                    colsample_bytree=0.6,
                    reg_lambda=2.0,
                    verbosity=-1,
                    n_jobs=1,
                    random_state=SEED,
                    deterministic=True,
                    force_col_wise=True,
                ),
                u,
            )
            fit(
                "xt_" + family,
                ExtraTreesClassifier(
                    n_estimators=250,
                    max_features=0.13,
                    n_jobs=1,
                    random_state=SEED,
                    min_samples_leaf=1,
                ),
                u,
            )
    for family in ("self", "screen", "time", "image"):
        z = "time" if family == "image" else family
        out["avg_" + family] = np.mean(
            [out["svc_" + family], out["mlp_" + family], out["gbm_" + z], out["xt_" + z]], axis=0
        )
    assert all(np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=2e-5) for p in out.values())
    save(path, q=q, train=train, val=val, **out)
    return mode, test, len(ix), len(q)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=9) as pool:
        for a in pool.map(train_survey, [(m, t) for m in sys.argv[1:] for t in VERS]):
            print(a, flush=True)
