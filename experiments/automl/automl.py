"""Direct FLAML 2.8.0 baselines, one official validation episode, one held-out episode.
Run from project root with .venv/bin/python research/course_report_20261212/bench/automl.py.
No per-episode overrides, no prior chosen output is read as training data.
"""

import os, sys, json, time, warnings, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent.parent
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2", WUWA_PURE="1")
sys.path[:0] = [
    str(HERE.parent / "deps"),
    str(R / "progressive_20261212"),
    str(R / "keyframes_20261212"),
]
from flaml import AutoML
import numpy as np
import sklearn, flaml
from common import VERS, split, SEED
from sklearn.metrics import f1_score
from scipy.ndimage import gaussian_filter1d
from scipy import sparse
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
warnings.filterwarnings("ignore", category=FutureWarning)


def conv(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


def write(path, d):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1, default=conv))
    tmp.replace(path)


def runfit(key, test, X, y, Xv, yv, metric, kind="classification"):
    fn = OUT / (key + "_" + test + ".log")
    if fn.exists():
        raise FileExistsError(fn)
    trial = []

    def loss(X_val, y_val, estimator, labels, X_train, y_train, *args, **kwargs):
        score = float(metric(estimator, X_val, y_val))
        trial.append([type(estimator).__name__, score])
        return 1.0 - score, {"score": score}

    if sparse.issparse(X):
        assert np.isfinite(X.data).all() and np.isfinite(Xv.data).all()
    else:
        assert np.isfinite(X).all() and np.isfinite(Xv).all()
    a = AutoML()
    candidates = ["lgbm", "rf", "extra_tree"] + (["lrl2"] if key == "ocr" else [])
    a.fit(
        X_train=X,
        y_train=y,
        X_val=Xv,
        y_val=yv,
        task=kind,
        metric=loss,
        estimator_list=candidates,
        max_iter=N,
        time_budget=-1,
        eval_method="holdout",
        retrain_full=False,
        auto_augment=False,
        sample=False,
        skip_transform=True,
        seed=SEED,
        n_jobs=2,
        verbose=0,
        log_file_name=str(fn),
        log_type="all",
    )
    assert (
        len(trial) > 0
        and a.best_estimator in candidates
        and abs(1 - a.best_loss - max(x[1] for x in trial)) < 1e-5
    )
    info = dict(
        features=X.shape[1],
        train_n=len(y),
        val_n=len(yv),
        winner=a.best_estimator,
        config=a.best_config,
        rounds=len(trial),
        score=1 - a.best_loss,
        trials=trial,
    )
    print(key, test, info["winner"], round(info["score"], 4), info["rounds"], flush=True)
    return a, info


def pp(m, x, used, size):
    p = np.zeros((x.shape[0], size), float)
    p[:, used] = m.predict_proba(x)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1, atol=1e-3)
    return p


def macro(m, x, y):
    return f1_score(y, m.predict(x), labels=np.unique(y), average="macro", zero_division=0)


def ocr(v):
    from common import gold, CLASSES
    from block_model import aligned, Basis, apply_links
    from sweep import matrix, normalized
    from formats import flags, resolve
    from block_score import macro as f

    tr, va = split(v)
    d = aligned("isolated")
    idx = lambda a: np.flatnonzero(np.isin(d["v"], a) & (d["src"] != "bulk"))
    i, j, k = idx(tr), idx([va]), idx([v])
    basis = Basis(d, i)
    basis.scale.pop("img")
    x = matrix(normalized(d, basis), "context").astype("f4")
    assert x.shape[0] == len(d["ix"])
    # Present classes get contiguous ids. Unseen validation classes retain separate ids.
    seen = np.unique(d["y"][i])
    code = np.r_[seen, np.setdiff1d(np.arange(len(CLASSES)), seen)]
    y = np.argsort(code)[d["y"]]
    a, info = runfit("ocr", v, x[i], y[i], x[j], y[j], macro)
    p = pp(a, x[k], seen, len(CLASSES))
    tags, labels = flags(d)
    q = resolve(apply_links(p.copy(), d["links"][k]), tags[k], labels[k], "counts")
    g = gold()
    mask = (g["v"] == v) & (g["src"] != "bulk")

    def score(prob):
        out = np.full(len(g["v"]), -1, int)
        out[d["ix"][k]] = prob.argmax(1)
        match = out[mask] >= 0
        y0, t = g["label"][mask], out[mask]
        assert len(k) == sum(match)
        return dict(
            n=int(mask.sum()),
            matched=len(k),
            correct=int((y0 == t).sum()),
            end=f(y0, t),
            conditional=f(y0[match], t[match]),
        )

    np.savez_compressed(OUT / f"ocr_{v}.npz", idx=d["ix"][k], p=p, q=q)
    return dict(
        info=info,
        raw=score(p),
        rules=score(q),
        unseen_val=[CLASSES[l] for l in set(d["y"][j]) - set(seen)],
    )


def topic(v):
    import series, episode_score as es
    from common import TOPICS

    train, val = split(v)
    raw, st, cols = series.create("isolated", "counts", v, "clean")

    def get(s):
        return series.apply(raw[s], st).T.copy()

    xt = np.vstack([get(u) for u in train])
    xv = get(val)
    x = get(v)
    keep = xt.std(0) > 1.0e-7
    xt, xv, x = xt[:, keep], xv[:, keep], x[:, keep]
    yt = np.concatenate([es.annotations(u)[0] for u in train])
    yv = es.annotations(val)[0]
    seen = np.unique(yt)
    assert len(seen) == len(TOPICS)
    a, info = runfit("topic", v, xt, yt, xv, yv, macro)
    p = pp(a, x, seen, len(TOPICS))
    np.savez_compressed(OUT / f"topic_{v}.npz", p=p)
    return dict(info=info, raw=es.topic_score(v, p.argmax(1)), dims=cols)


def boundary(v):
    import episode_score as es
    from cut_advanced import arrays, target_v

    train, val = split(v)

    # Same input as the specialist detectors. Single target, 5-second soft labels.
    def get(s):
        return arrays("isolated", "counts", s, train, "special")

    xt = np.vstack([get(u) for u in train])
    xv = get(val)
    x = get(v)
    keep = xt.std(0) > 1.0e-7
    xt, xv, x = xt[:, keep], xv[:, keep], x[:, keep]
    yt = np.concatenate([target_v(u, "all", 5.0) for u in train])
    yv = target_v(val, "all", 5.0)

    def score(model, xx, yy):
        return 1.0 - np.mean((model.predict(xx) - yy) ** 2)

    a, info = runfit("boundary", v, xt, yt, xv, yv, score, "regression")
    smooth = lambda b: gaussian_filter1d(np.asarray(b, float), 1.5)
    validation = smooth(a.predict(xv))
    rule = es.validate_rule(val, validation)
    score = smooth(a.predict(x))
    m, arr = es.evaluate(v, score, rule)
    np.savez_compressed(OUT / f"boundary_{v}.npz", **arr)
    return dict(info=info, **m, rule=rule)


def rank(v):
    from datasets3 import fold, quality, layout, data
    from metrics3 import order, evaluate
    from deployed3 import evaluate_auto, top

    tr, va = split(v)
    g = fold(v)
    view = "gist"
    xt = g["fit"].matrix(view)[0]
    xv = g["val"].matrix(view)[0]
    yt = (g["fit"].y > 0).astype(int)
    yv = (g["val"].y > 0).astype(int)

    def ndcg(m, x, y):
        return quality(m.predict_proba(x)[:, 1], g["val"])

    a, info = runfit("rank", v, xt, yt, xv, yv, ndcg)

    def predict(gr):
        return a.predict_proba(gr.matrix(view)[0])[:, 1]

    p = predict(g["test"])
    ref = evaluate(v, order(g["test"].q, p))
    scores = {}
    rest = {}
    for mode in ("auto", "phase5", "phase10", "shift3", "shift-3"):
        d = g["auto"] if mode == "auto" else data([v], tr, mode)
        z = predict(d)
        assert len(d.q) == len(g["auto"].q)
        for t, s in zip(d.t, z):
            scores.setdefault(int(t), []).append(float(s))
        if mode == "auto":
            orig = top(d.q, order(d.q, z))
            rest["original"] = evaluate_auto(v, d.q, orig)
    q = layout(v, "many_auto")
    assert set(int(t) for r in q for t in r["t"]) == set(scores)
    pm = np.asarray([np.mean(scores[t]) for r in q for t in r["t"]])
    pick = top(q, order(q, pm))
    full = evaluate_auto(v, q, pick)
    two = evaluate_auto(v, q, [s[:2] for s in pick])
    np.savez_compressed(OUT / f"rank_{v}.npz", p=p, many=pm)
    return dict(info=info, ref=ref, **rest, three=full, two=two)


def start(name, v):
    path = OUT / f"{name}_{v}.json"
    assert not path.exists()
    tr, va = split(v)
    assert len(tr) == 7 and not set(tr) & {v, va}
    t0 = time.time()
    with threadpool_limits(limits=2):
        data = {"ocr": ocr, "topic": topic, "boundary": boundary, "rank": rank}[name](v)
    write(
        path,
        dict(
            name=name,
            test=v,
            train=tr,
            validation=va,
            seed=SEED,
            seconds=time.time() - t0,
            flaml=flaml.__version__,
            sklearn=sklearn.__version__,
            **data,
        ),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=("ocr", "topic", "boundary", "rank"))
    parser.add_argument("v", choices=VERS)
    parser.add_argument("--iters", type=int, default=24)
    parser.add_argument("--run", default="A24")
    args = parser.parse_args()
    if not args.run.isidentifier() or args.iters < 1:
        parser.error("Expected a simple run name and positive trial count")
    OUT = HERE / args.run
    OUT.mkdir(exist_ok=True)
    N = args.iters
    start(args.name, args.v)
