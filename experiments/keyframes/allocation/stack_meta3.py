"""Nested second-pass conditional utility models. All model inputs are independent of the target video's labels."""

from stack_base3 import *
from exposure3 import values
from metrics3 import ham, h
from seconds3 import stack
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from scipy.special import expit
import joblib


def normalize(x, axis=-1):
    return (x - np.mean(x, axis=axis, keepdims=True)) / np.std(x, axis=axis, keepdims=True).clip(
        0.0001
    )


def group(v, r, raw, X, expo):
    score = normalize(raw).mean(0)
    n = len(score)
    t = np.array(r["t"])
    rank = np.argsort(-score, kind="stable")
    index = rank.argsort()
    top = rank[:6]
    edges = np.minimum(np.arange(6), n - 1)
    base = rank[edges]
    div = ham(h(v)[t])
    d = np.abs(t[:, None] - t[None, :])
    far = d.max(1)
    left = np.arange(n)[None, :] < np.arange(n)[:, None]
    better = index[None, :] < index[:, None]
    a = [
        score,
        normalize(score),
        index,
        1 / (1 + index),
        (index + 0.5) / n,
        r["cut"],
        (t - r["start"]) / max(r["end"] - r["start"], 1),
        np.full(n, n),
        np.full(n, r["end"] - r["start"]),
        far,
        expo[:, [0, 1, 2, 9, 30]],
        X,
    ]
    for u in (raw[:2].mean(0), raw[2:].mean(0), score):
        order = (-u).argsort(kind="stable")
        i = order.argsort()
        a.extend(
            [
                u,
                i,
                u - u.mean(),
                u - u.max(),
                u - u[order[min(5, n - 1)]],
                normalize(u),
                np.full(n, u.std()),
                u - u[order[np.minimum(i + 1, n - 1)]],
                u - u[order[np.maximum(i - 1, 0)]],
            ]
        )
    for u in (raw[:2], raw[2:], normalize(raw)):
        a.extend([u.std(0), u.min(0), u.max(0)])
    ranks = np.argsort(np.argsort(-raw, axis=1, kind="stable"), axis=1)
    a.extend(
        [
            ranks.mean(0),
            ranks.std(0),
            (ranks == 0).mean(0),
            (ranks < 3).mean(0),
            ranks.min(0),
            ranks.max(0),
        ]
    )
    for num in (1, 3, 6):
        k = base[:num]
        m = div[:, k]
        near = d[:, k]
        strong = better[:, k]
        a.extend(
            [
                m.mean(1),
                m.max(1),
                np.where(strong, m, 64).min(1),
                np.where(strong, near, 1000).min(1),
                np.where(m == 0, 64, m).min(1),
                np.where(near == 0, 1000, near).min(1),
                (m < 12).sum(1),
                score - score[k].mean(),
            ]
        )
    for neigh in ((div < 12), (div < 20), d <= 3, (div < 10) & (d <= 3)):
        a.extend(
            [
                neigh.sum(1),
                (neigh & better).sum(1),
                (neigh & left).sum(1),
                np.where(neigh, score[None, :], -20.0).max(1) - score,
                (neigh @ score) / neigh.sum(1),
            ]
        )
    m = stack(*a)
    assert np.isfinite(m).all()
    return m, index, score


def features(tr, v, mode, supervise=False):
    q, x, names = matrix(v, "many_" + mode, False)
    e = values(v, mode, q)
    scores = load(tr, v, mode)
    return summarise(v, q, x, names, e, scores, mode, tr, supervise)


def summarise(v, q, x, names, e, scores, mode, tr, supervise=False):
    # A fixed small set of pixels, time, audio, OCR and layout features. No supervised channels.
    choose = {
        "position": [0, 2, 3, 9, 10, 11, 16, 18],
        "vrel": [33, 87],
        "comp": [7],
        "motion": [13, 20, 4, 16],
        "recur": [38, 42],
        "track": [14, 21, 22, 42],
        "ocr": [9, 10, 12, 35],
        "context": [45],
        "trel": [0, 78],
        "quality": [9],
        "local": [9],
    }
    indices = [
        i
        for i, n in enumerate(names)
        if int(n.split("_")[-1]) in choose.get(n.rsplit("_", 1)[0], [])
    ]
    x = x[:, indices]
    Z = []
    lab = []
    jj = []
    prior = []
    if supervise:
        assert mode.startswith("perturb") and v not in tr and len(tr) == 6
        gold = refs(v)
    for r, k in slices(q):
        if supervise and gold[r["j"]]["status"] != "B":
            continue
        a, i, b = group(v, r, scores[:, k], x[k], e[k])
        if supervise:
            g = gold[r["j"]]
            sel = set(t for t, y in zip(g["t"], g["g"]) if y > 0)
            lab.extend(int(t in sel) for t in r["t"])
        Z.append(a)
        jj.extend(i)
        prior.extend(b)
    return np.vstack(Z), np.array(jj), np.asarray(prior), np.array(lab, dtype=int)


def fit_meta(test):
    tr, val = split(test)
    start = time.monotonic()
    out = STACK / "second" / test
    out.mkdir(exist_ok=True, parents=True)
    ledger = read(STACK / "ledger.json")
    assert ledger["plan"] == sha(ROOT / "stack_plan.json")
    with threadpool_limits(limits=1):
        sets = []
        for v in tr:
            inner = tuple(s for s in tr if s != v)
            assert len(set(inner) & {test, val, v}) == 0
            assert any(
                r["test"] == test and r["scored"] == v and tuple(r["fit"]) == inner
                for r in ledger["rows"]
            )
            for m in P["train"]:
                sets.append(features(inner, v, m, True))
        X = np.vstack([z[0] for z in sets])
        r = np.concatenate([z[1] for z in sets])
        y = np.concatenate([z[3] for z in sets])
        assert len(X) == len(y) == len(r)
        models = {}
        info = {}
        for count in [6, 99]:
            active = r < count
            t = X[active]
            target = y[active]
            opts = {
                "logistic": make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.02, max_iter=1500, random_state=CAL_SEEDS[0]),
                ),
                "extra_trees": ExtraTreesClassifier(
                    n_estimators=290,
                    min_samples_leaf=30,
                    max_features=0.25,
                    max_depth=11,
                    n_jobs=1,
                    random_state=CAL_SEEDS[0],
                ),
            }
            for name, obj in opts.items():
                obj.fit(t, target)
                label = f"{name}_{count}"
                models[label] = obj
                joblib.dump(obj, out / f"{label}.joblib", compress=3)
            params = dict(
                seed=CAL_SEEDS[0],
                objective="binary",
                num_leaves=7,
                min_data_in_leaf=130,
                max_depth=4,
                learning_rate=0.044,
                lambda_l2=6.0,
                feature_fraction=0.68,
                force_col_wise=True,
                deterministic=True,
                max_bin=63,
                num_threads=1,
                verbosity=-1,
            )
            bst = lgb.train(params, lgb.Dataset(t, label=target), num_boost_round=90)
            label = f"lightgbm_{count}"
            models[label] = bst
            bst.save_model(str(out / (label + ".txt")))
            info[str(count)] = dict(fit=len(t), positive=int(target.sum()), dim=t.shape[1])
        for v, mode in ((val, "dev_auto"), (test, "auto")):
            a, index, prior, lab = features(tr, v, mode)
            assert len(lab) == 0
            scores = {}
            for name, model in models.items():
                if name.startswith("lightgbm"):
                    pred = model.predict(a, num_threads=1)
                else:
                    pred = model.predict_proba(a)[:, 1]
                assert np.isfinite(pred).all() and np.all((0 <= pred) & (pred <= 1))
                scores[name] = pred
            for count in [6, 99]:
                scores[f"mix_{count}"] = np.mean(
                    [scores[f"{m}_{count}"] for m in PLAN["meta"]["models"]], 0
                )
            save(
                out / f"{mode}.npz",
                v=v,
                train=tr,
                t=flat(layout(v, "many_" + mode)),
                prior=prior,
                index=index,
                **scores,
            )
        dump(
            out / "meta.json",
            dict(
                train=tr,
                test=test,
                validation=val,
                seeds=CAL_SEEDS,
                model=info,
                control=sha(ROOT / "stack_plan.json"),
            ),
            True,
        )
        print(test, info["6"], round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(fit_meta, VERS))
