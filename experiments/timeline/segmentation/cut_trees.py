"""Chapter candidate learning with context contrasts and soft supervision."""

from common import *
from timebase import delta, window
from transfer import profiles
from episode_score import *
from scipy.ndimage import gaussian_filter1d, distance_transform_edt, maximum_filter1d
from scipy.special import expit, logit
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import argparse


def targets(v, sigma=4.5):
    y, b = annotations(v)
    d = np.ones(len(y), bool)
    d[b] = False
    dist = distance_transform_edt(d)
    return np.exp(-0.5 * (dist / sigma) ** 2).astype("f4")


def base_features(mode, family, v, train, setting):
    src = dict(np.load(ROOT / "timeline" / mode / (v + ".npz")))
    no_embed = setting in ("clean", "cleanocr", "cleanav")
    features = [src["vnov"][:, 60:] if no_embed else src["vnov"]]
    # only the audio and visual columns of the summary statistics
    ix = [*range(10), 15, 16, 19, 20]
    if no_embed:
        ix = [k for k in range(src["basic"].shape[1]) if k not in (15, 16)]
        if setting == "cleanav":
            ix = [*range(10), 19, 20]
        stats = (
            src["stats"].reshape(len(src["basic"]), 9, -1)[:, :, ix].reshape(len(src["basic"]), -1)
        )
        features.extend([src["basic"][:, ix], stats])
        if setting != "cleanav":
            features.extend([src["tnov"], delta(src["cues"], (8, 26))])
    elif setting == "av":
        features += [
            src["basic"][:, ix],
            src["stats"].reshape(len(src["basic"]), 9, -1)[:, :, ix].reshape(len(src["basic"]), -1),
        ]
    else:
        features.extend([src[k] for k in ("tnov", "basic", "stats")])
        features.extend([delta(src["cues"], (8, 26))])
    if setting == "clean":
        assert family in ("time", "norm", "counts", "ctx", "graph", "simple", "off", "mentions")
    if setting in ["roles", "local", "hard", "adaptive", "clean"]:
        if family == "off":
            features.extend(
                [np.zeros((len(src["basic"]), 30), "f4"), np.zeros((len(src["basic"]), 102), "f4")]
            )
        else:
            role, change = profiles(mode, family, v, train)
            features.extend([change, delta(role[:, :17], (8, 26))])
    if setting in ["local", "hard", "adaptive"]:
        # Sharp cuts may be placed a few seconds before or after a human chapter mark.
        x = np.column_stack(
            (src["basic"], src["vnov"][:, ::5], src["tnov"][:, ::5], change[:, ::5])
        )
        features.extend(
            (maximum_filter1d(x, size=11, axis=0), window(x, 4), window(x, 15), x - window(x, 10))
        )
    return np.ascontiguousarray(np.column_stack(features), dtype="f4")


def output_root(mode, family, s):
    return ROOT / "cuts" / (mode + "_" + family) / s


def fit_one(job):
    threadpool_limits(limits=1)
    mode, family, setting, test = job
    train, val = split(test)
    dest = output_root(mode, family, setting) / test
    file = dest / "out.json"
    if file.exists():
        return test, "cached"
    dest.mkdir(exist_ok=True, parents=True)
    xs = {v: base_features(mode, family, v, train, setting) for v in VERS}
    sigma = 5.0 if setting != "hard" else 2.25
    y = {v: targets(v, sigma) for v in VERS}
    tx = np.vstack([xs[v] for v in train])
    ty = np.concatenate([y[v] for v in train])
    ds = lgb.Dataset(tx, label=ty)
    params = dict(
        objective="cross_entropy",
        metric="cross_entropy",
        learning_rate=0.055,
        num_leaves=12,
        max_depth=5,
        max_bin=63,
        min_data_in_leaf=45,
        lambda_l2=5.0,
        feature_fraction=0.24,
        bagging_fraction=0.78,
        bagging_freq=1,
        num_threads=2,
        seed=SEED,
        deterministic=True,
        verbosity=-1,
        force_col_wise=True,
    )
    model = lgb.train(params, ds, num_boost_round=158)
    steps = (48, 98, 158)
    checks = []
    for step in steps:
        p = model.predict(xs[val], num_iteration=step, num_threads=1)
        checks.append((float(np.square(p - y[val]).mean()), step))
    best = min(checks)[1]
    model.save_model(str(dest / "model.txt"), num_iteration=best)
    preds = {v: model.predict(xs[v], num_iteration=best, num_threads=1) for v in [val, test]}
    s = {v: gaussian_filter1d(preds[v], 1.9) for v in (val, test)}
    rule = validate_rule(val, s[val])
    m, a = evaluate(test, s[test], rule)
    save(dest / "scores.npz", pred=preds[test], validation=s[val], valid_raw=preds[val], **a)
    dump(
        file,
        dict(
            train=train,
            validation=val,
            test=test,
            ncols=tx.shape[1],
            steps=checks,
            best=best,
            sigma=sigma,
            metrics=m,
        ),
        True,
    )
    return setting, test, round(m["equal"]["S10"], 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("family")
    ap.add_argument("settings", nargs="+")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    for s in a.settings:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            list(pool.map(fit_one, [(a.mode, a.family, s, v) for v in VERS]))
        dest = output_root(a.mode, a.family, s)
        finish(dest, {v: read(dest / v / "out.json")["metrics"] for v in VERS})


if __name__ == "__main__":
    main()
