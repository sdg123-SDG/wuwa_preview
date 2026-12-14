"""Tree bagging and independent seed repeats, trained only on B groups. Retains all model scores."""

from trees3 import *
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
import joblib

SEEDS = (SEED, 44021, 81769, 30871, 76097)


def forest(g, test, family, model, view, kind, weighted=False, n=350):
    X = {k: a.matrix(view)[0] for k, a in g.items()}
    df = g["fit"]
    y = (df.y > 0).astype(int)
    wt = None
    if weighted:
        positive = np.bincount(df.index, weights=y)
        wt = 1 / np.where(y, positive[df.index], (df.lengths - positive)[df.index]).clip(1)
        wt = wt / wt.mean()
    steps = [3, 12, 32]
    perf = []
    best = -1.0
    path = modelpath(family, model, test)
    for leaf in steps:
        base = ExtraTreesClassifier if kind == "xt" else RandomForestClassifier
        m = base(
            n_estimators=n,
            min_samples_leaf=leaf,
            random_state=SEED,
            max_features="sqrt",
            n_jobs=2,
            max_depth=15,
        )
        m.fit(X["fit"], y, sample_weight=wt)
        value = quality(m.predict_proba(X["val"])[:, 1], g["val"])
        perf.append([leaf, value])
        if value > best:
            best = value
            win = m
    win.n_jobs = 1
    scores = {k: win.predict_proba(a)[:, 1] for k, a in X.items() if k != "fit"}
    joblib.dump(win, path / "forest.joblib", compress=3)
    output(
        family,
        model,
        test,
        g,
        scores,
        dict(
            backend="forest",
            view=view,
            kind=kind,
            n=n,
            leaf=win.min_samples_leaf,
            weighted=weighted,
            grid=perf,
        ),
    )


def infer_forest(d, x, dr, spec):
    return joblib.load(dr / "forest.joblib").predict_proba(x)[:, 1].astype("f4")


def seedbag(g, test, fam, name, view, model, drop=0.47):
    X = {k: a.matrix(view)[0] for k, a in g.items()}
    names = g["fit"].matrix(view)[1]
    children = []
    preds = defaultdict(list)
    for j, seed in enumerate(SEEDS):
        nm = name + "_" + str(seed)
        children.append(f"{fam}_members/{nm}")
        if not dest(fam + "_members", nm, test).exists():
            kw = dict(feature_fraction=drop, num_leaves=9, min_data_in_leaf=52, lambda_l2=2.0)
            tree(g, test, fam + "_members", view, model, X, names, seed=seed, label=nm, kwargs=kw)
        with np.load(dest(fam + "_members", nm, test)) as f:
            for k in ("val", "test", "auto"):
                preds[k].append(f[k])
    output(
        fam,
        name,
        test,
        g,
        {k: np.mean(a, 0) for k, a in preds.items()},
        dict(view=view, members=children, kind="raw", seeds=SEEDS),
    )


def work_f(job):
    test, args = job
    g = fold(test)
    ts = time.monotonic()
    with threadpool_limits(limits=1):
        for name in args.plans:
            if dest(args.family, name, test).exists() and not args.force:
                continue
            algo, view = name.split("_")
            if algo in ("xt", "wt", "rf"):
                forest(
                    g,
                    test,
                    args.family,
                    name,
                    view,
                    "rf" if algo == "rf" else "xt",
                    algo == "wt",
                    args.size,
                )
            else:
                seedbag(g, test, args.family, name, view, algo)
            print(test, name, round(time.monotonic() - ts, 1), flush=True)
    return test


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "plans",
        nargs="*",
        default=[
            "xt_gist",
            "wt_gist",
            "xt_baseplus",
            "rf_brief",
            "lambda_baseplus",
            "binary_rich",
            "binary_gist",
            "lambda_full",
        ],
    )
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--family", default="bag")
    p.add_argument("--size", type=int, default=350)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        print(list(pool.map(work_f, [(v, args) for v in VERS])))
