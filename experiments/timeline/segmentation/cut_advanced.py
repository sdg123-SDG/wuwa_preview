"""Specialize change detection into transitions within a topic and switches to a different topic."""

from cut_trees import *
from branch import proba
from timebase import prepost, nov, delta
from scipy.ndimage import distance_transform_edt


def arrays(mode, family, v, train, setting):
    if setting == "lean":
        setting = "clean"
    pure = setting in ("clean", "guided", "cue", "special", "blank", "enriched", "focused")
    base = base_features(
        mode, family, v, train, "cleanocr" if setting == "blank" else ("clean" if pure else "roles")
    )
    src = dict(np.load(ROOT / "motion" / mode / (v + ".npz")))
    parts = [base]
    if setting in ("clean", "guided", "blank", "special", "vision", "full", "enriched", "focused"):
        parts.extend([src[k] for k in ("markers", "recurrence", "changes", "extreme")])
    if setting == "cue":
        parts.extend([src["markers"]])
    if not pure:
        parts.append(src["vision"])
    if setting in ("guided", "full", "special", "enriched", "focused", "blank"):
        pred = proba(mode, v, train, "plain" if pure else "lens")
        aux = [nov(pred), delta(pred, (8, 21))]
        for r in (4, 10, 25):
            a, b = prepost(pred, r)
            aux.append(
                np.column_stack(
                    [
                        np.abs(a - b).sum(1),
                        a.max(1),
                        b.max(1),
                        a.argmax(1) != b.argmax(1),
                        (a * b).sum(1),
                    ]
                )
            )
        parts.extend(aux)
    return np.ascontiguousarray(np.column_stack(parts), dtype="f4")


def target_v(v, kind, sigma):
    y, b = annotations(v)
    same = y[b] == y[b - 1]
    use = np.ones(len(y), bool)
    take = b if kind == "all" else b[same] if kind == "same" else b[~same]
    use[take] = False
    d = distance_transform_edt(use)
    return np.exp(-0.5 * (d / sigma) ** 2).astype("f4")


def root_dir(mode, family, setting):
    return output_root(mode, family, "motion_" + setting)


def job(spec):
    threadpool_limits(limits=1)
    mode, family, setting, test = spec
    train, val = split(test)
    root = root_dir(mode, family, setting) / test
    file = root / "out.json"
    if file.exists():
        return test, "cached"
    root.mkdir(parents=True, exist_ok=True)
    d = {v: arrays(mode, family, v, train, setting) for v in VERS}
    X = np.vstack([d[v] for v in train])
    variants = (
        ["all", "same", "switch"] if setting in ("special", "full", "focused", "lean") else ["all"]
    )
    sigma = 3.0 if setting == "focused" else 5.0
    trace = {}
    q = {}
    u = {}
    for i, k in enumerate(variants):
        tar = np.concatenate([target_v(v, k, sigma) for v in train])
        ds = lgb.Dataset(X, label=tar)
        params = dict(
            objective="cross_entropy",
            metric="cross_entropy",
            learning_rate=0.05,
            num_leaves=15,
            max_depth=6,
            max_bin=63,
            min_data_in_leaf=48,
            lambda_l2=5.0,
            feature_fraction=0.18,
            bagging_fraction=0.76,
            bagging_freq=1,
            num_threads=2,
            seed=SEED + 100 * i + int(test[-1]),
            deterministic=True,
            verbosity=-1,
            force_col_wise=True,
        )
        model = lgb.train(params, ds, num_boost_round=204)
        e = target_v(val, k, sigma)
        checks = [
            (float(np.mean((model.predict(d[val], num_iteration=j, num_threads=1) - e) ** 2)), j)
            for j in (55, 105, 155, 204)
        ]
        best = min(checks)[1]
        trace[k] = dict(checks=checks, best=best)
        model.save_model(str(root / (k + ".txt")), num_iteration=best)
        for v, samples in [(val, q), (test, u)]:
            pred = model.predict(d[v], num_iteration=best, num_threads=1)
            samples[k] = gaussian_filter1d(pred, 1.8)

    def total(p):
        if len(variants) == 1:
            return p["all"]
        return (p["all"] + p["same"] + p["switch"]) * 0.5

    vs = total(q)
    ts = total(u)
    rule = validate_rule(val, vs)
    m, s = evaluate(test, ts, rule)
    save(root / "scores.npz", validation=vs, **s, **u, **{"valid_" + k: b for k, b in q.items()})
    dump(
        file,
        dict(
            train=train,
            val=val,
            test=test,
            mode=mode,
            setting=setting,
            family=family,
            sigma=sigma,
            ncols=X.shape[1],
            trace=trace,
            metrics=m,
        ),
        True,
    )
    return test, round(m["equal"]["F10"], 3), round(m["equal"]["S10"], 3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode")
    p.add_argument("family")
    p.add_argument("settings", nargs="+")
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for s in a.settings:
            list(pool.map(job, [(a.mode, a.family, s, v) for v in VERS]))
            root = root_dir(a.mode, a.family, s)
            finish(root, {v: read(root / v / "out.json")["metrics"] for v in VERS})
