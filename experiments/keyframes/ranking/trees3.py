"""Small supervised rankers. Stopping is selected exclusively by nDCG@3 on validation B chapters."""

from datasets3 import *
from concurrent.futures import ProcessPoolExecutor
import lightgbm as lgb, time
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits
from itertools import chain


def pairsamples(g, x):
    p = []
    w = []
    for row, j in slices(g.truth):
        pos = np.flatnonzero(row["g"])
        neg = np.flatnonzero(np.asarray(row["g"]) == 0)
        if len(neg) == 0:
            continue
        delta = x[j][pos, None, :] - x[j][neg]
        p.append(delta.reshape(-1, x.shape[1]))
        w.extend([1 / (len(pos) * np.sqrt(len(neg)))] * (len(pos) * len(neg)))
    y = np.vstack(p)
    weights = np.array(w) / np.mean(w)
    return np.vstack([y, -y]), np.r_[np.ones(len(y)), np.zeros(len(y))], np.tile(weights, 2)


def linear(g, test, fam, view, model, xx, names):
    m = model + "_" + view
    dest0 = modelpath(fam, m, test)
    x, avg, sd = prep(xx["fit"], xx)
    if model == "pairs":
        X, y, wt = pairsamples(g["fit"], x["fit"])
    else:
        X = x["fit"]
        y = g["fit"].y > 0
        wt = None
    cs = [0.0001, 0.0005, 0.002, 0.01, 0.05, 0.25]
    trials = []
    best = -np.inf
    for c in cs:
        clf = LogisticRegression(
            C=c, max_iter=500, tol=1e-5, fit_intercept=model != "pairs", random_state=SEED
        )
        clf.fit(X, y, sample_weight=wt)
        scores = {k: clf.decision_function(a) for k, a in x.items() if k != "fit"}
        metric = quality(scores["val"], g["val"])
        trials.append([c, metric])
        if metric > best:
            best = metric
            win = scores
            cc = c
            save(
                dest0 / "linear.npz",
                coef=clf.coef_.astype("f4"),
                offset=np.asarray(clf.intercept_, dtype="f4"),
                mu=avg,
                sd=sd,
                names=names,
            )
    output(
        fam,
        m,
        test,
        g,
        win,
        dict(view=view, objective=model, reg=cc, params=trials, dim=len(names)),
    )


def tree(g, test, fam, view, model, xx, names, seed=SEED, label=None, kwargs=None, rounds=None):
    m = label or model + "_" + view
    dest0 = modelpath(fam, m, test)
    params = dict(
        learning_rate=0.045,
        num_leaves=9,
        min_data_in_leaf=52,
        max_depth=5,
        verbosity=-1,
        lambda_l2=2.0,
        feature_fraction=0.52,
        bagging_fraction=1.0,
        seed=seed,
        deterministic=True,
        num_threads=2,
        force_col_wise=True,
        max_bin=63,
        objective={
            "lambda": "lambdarank",
            "xend": "rank_xendcg",
            "binary": "binary",
            "reg": "regression",
            "weighted": "binary",
        }[model],
    )
    fit = g["fit"]
    y = fit.y
    wt = None
    group = None
    if model == "weighted":
        size = fit.lengths
        pos = np.bincount(fit.index, weights=y > 0)
        wt = np.where(y > 0, 1 / pos[fit.index], 1 / (size - pos).clip(1)[fit.index])
        wt = wt / wt.mean()
    if model in ("binary", "weighted"):
        y = (y > 0).astype(int)
    if model in ("lambda", "xend"):
        params.update(label_gain=[0, 1, 3], lambdarank_truncation_level=6)
        group = fit.lengths
    params.update(kwargs or {})
    steps = rounds or [24, 48, 80, 120, 180, 260, 360]
    ds = lgb.Dataset(xx["fit"], label=y, group=group, weight=wt, feature_name=list(names))
    bst = lgb.train(params, ds, num_boost_round=max(steps))
    scores = [bst.predict(xx["val"], num_iteration=i, raw_score=True, num_threads=1) for i in steps]
    metric = [quality(s, g["val"]) for s in scores]
    it = steps[int(np.argmax(metric))]
    out = {
        k: bst.predict(x, num_iteration=it, raw_score=True, num_threads=1)
        for k, x in xx.items()
        if k != "fit"
    }
    bst.save_model(str(dest0 / "tree.txt"), num_iteration=it)
    imp = bst.feature_importance(importance_type="gain", iteration=it)
    order = np.argsort(-imp)[:30]
    config = dict(
        view=view,
        objective=model,
        dim=len(names),
        best=it,
        options=params,
        grid=list(zip(steps, metric)),
        top={names[i]: float(imp[i]) for i in order},
    )
    output(fam, m, test, g, out, config)


def work(job):
    test, plan, fam, overwrite = job
    with threadpool_limits(limits=1):
        t = time.monotonic()
        g = fold(test)
        last = ""
        for part in plan:
            model, view = part.split("_", 1)
            if dest(fam, part, test).is_file() and not overwrite:
                continue
            if last != view:
                last = view
                xx = {k: d.matrix(view)[0] for k, d in g.items()}
                names = g["val"].matrix(view)[1]
            if model in ("pairs", "logit"):
                linear(g, test, fam, view, model, xx, names)
            else:
                tree(g, test, fam, view, model, xx, names)
        return test, len(plan), round(time.monotonic() - t, 2)


def run():
    p = argparse.ArgumentParser()
    p.add_argument(
        "plan",
        nargs="*",
        default=[
            "lambda_full",
            "binary_full",
            "lambda_time",
            "lambda_vision",
            "lambda_text",
            "lambda_role",
            "lambda_static",
            "lambda_ocr",
            "xend_full",
            "weighted_full",
            "logit_brief",
            "pairs_brief",
            "lambda_brief",
            "binary_brief",
        ],
    )
    p.add_argument("--family", default="first")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(9) as pool:
        for r in pool.map(work, [(v, args.plan, args.family, args.force) for v in VERS]):
            print(r, flush=True)


if __name__ == "__main__":
    run()
