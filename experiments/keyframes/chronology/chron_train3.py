"""Transfer the existing advisory and shifted training recipes to past-only windows."""

from chron_topics3 import *
from datasets3 import Group, quality
from features3 import cross
from deploy_only3 import assemble, combined_matrix
from extra3 import content
from jitter_data3 import union
from jitter3 import augmented_train, valfunc
import need3 as need
import lightgbm as lgb
import time

SPEC = read(ROOT / "chrono_stress_plan.json")
JIT = read(ROOT / "jitter_plan.json")
SEEDBANK = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}
OUT = lambda te: WORK / te / "operational"


def parts(v, tr, mode):
    q = layout(v, mode)
    z = {}
    for d in ("features", "extra"):
        with np.load(ROOT / d / mode / (v + ".npz")) as f:
            assert np.array_equal(f["t"], flat(q))
            z.update({k: f[k] for k in f.files if k != "t"})
    d = cross(v, mode, tr, rows=q, write=False, profiles_override=profiles(tr, v))
    assert not z.keys() & d.keys()
    return Group((v,), q, {**z, **d})


def reference(vs, tr):
    blobs = [parts(v, tr, "ref") for v in vs]
    m = [need.features(d) for d in blobs]
    gate = {k: np.vstack([b[k] for b in m]) for k in m[0]}
    labs = sum([test_labs(v, True) for v in vs], [])
    xs = []
    mask = []
    for v, g in zip(vs, blobs):
        x, names = g.matrix("gist")
        assert x.shape[1] == 393
        mask = np.repeat([r["status"] == "B" for r in refs(v)], g.lengths)
        xs.append(x[mask])
        assert np.array_equal(g.t[mask], flat(test_labs(v, True)))
    group = Group(tuple(vs), labs, {}, labs)
    return gate, np.vstack(xs), group, names


def advice(tr, val, fit, valid, path):
    st, n = need.labels(tr)
    ok = np.isin(st, ["A", "B"])
    b = st == "B"
    sv, nv = need.labels([val])
    ov = np.isin(sv, ["A", "B"])
    bv = sv == "B"
    bank = {
        k: need.classifier(typ).fit(fit[view][ok], b[ok]) for k, (view, typ) in need.PLAN.items()
    }
    bank["count"] = [need.sizes_model().fit(fit["full"][b], n[b] >= j) for j in (2, 3)]
    pred = need.gate_predict(bank, valid)
    joblib.dump(bank, path / "advisory.joblib", compress=2)
    return dict(
        gate=need.decide(pred["mix"][ov], bv[ov], 0.95),
        limit=need.threshold_count(pred["count"][bv], nv[bv]),
    )


def dev_shift(te, val):
    with np.load(WORK / te / f"bound_{val}.npz") as z:
        cuts = z["cuts"]
    h = phraw(val)
    n = len(h)
    edges = np.r_[0, cuts, n]
    q = [
        union(h, n, val, i, int(a), int(b))[0]
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))
    ]
    sig = dict(np.load(ROOT / f"signals/{val}.npz"))
    _, _, info, sub = content(val)
    group = assemble(val, q, "valid_rolling", sig, (info, sub), False)
    return q, *combined_matrix(group)


def build_tree(path, config, X, y, names, group, steps, val_x, score):
    ds = lgb.Dataset(X, label=y, group=group, feature_name=list(names))
    mod = lgb.train(config, ds, num_boost_round=max(steps))
    results = [
        float(score(mod.predict(val_x, num_iteration=s, raw_score=True, num_threads=1)))
        for s in steps
    ]
    best = steps[int(np.argmax(results))]
    mod.save_model(str(path), num_iteration=best)
    return dict(
        steps=steps, valid=results, rounds=best, seed=config["seed"], objective=config["objective"]
    )


def run(te):
    tr, val = windows(te)
    path = OUT(te)
    path.mkdir(exist_ok=True, parents=True)
    st = time.monotonic()
    with threadpool_limits(limits=1):
        vf, vx, vg, names = reference([val], tr)
        f, x, g, train_names = reference(tr, tr)
        assert names == train_names
        gates = advice(tr, val, f, vf, path)
        vq, V, nm = dev_shift(te, val)
        X, Y, groups, N, records = augmented_train(tr, "many")
        assert N == nm and all(r[0] in tr for r in records)
        score = valfunc(val, vq)
        cfg = dict(
            learning_rate=0.045,
            num_leaves=9,
            min_data_in_leaf=52,
            max_depth=5,
            verbosity=-1,
            lambda_l2=2.0,
            objective="binary",
            feature_fraction=0.47,
            bagging_fraction=1.0,
            deterministic=True,
            num_threads=1,
            force_col_wise=True,
            max_bin=63,
        )
        shift = dict(
            learning_rate=0.047,
            num_leaves=12,
            min_data_in_leaf=100,
            max_depth=5,
            verbosity=-1,
            lambda_l2=3.0,
            feature_fraction=0.54,
            bagging_fraction=0.85,
            bagging_freq=1,
            num_threads=1,
            deterministic=True,
            force_col_wise=True,
            max_bin=63,
        )
        recipes = {}
        for tag in SPEC["sets"]:
            seeds = SEEDBANK[tag]
            recipe = {}
            for i, seed in enumerate(seeds):
                name = f"{tag}_binary_{i}.txt"
                recipe[name] = build_tree(
                    path / name,
                    dict(cfg, seed=seed),
                    x,
                    (g.y > 0).astype(int),
                    names,
                    None,
                    [24, 48, 80, 120, 180, 260, 360],
                    vx,
                    lambda y: quality(y, vg),
                )
            for j, key in enumerate(JIT["models"]):
                for i, seed in enumerate(seeds[:2]):
                    label = key == "lambda"
                    params = dict(shift, seed=seed, objective="lambdarank" if label else "binary")
                    if label:
                        params.update(label_gain=[0, 1, 3], lambdarank_truncation_level=6)
                    name = f"{tag}_shift_{2 * j + i}.txt"
                    recipe[name] = build_tree(
                        path / name,
                        params,
                        X,
                        Y if label else (Y > 0).astype(int),
                        N,
                        groups if label else None,
                        JIT["early_stop_rounds"],
                        V,
                        score,
                    )
            recipes[tag] = recipe
            print(te, tag, round(time.monotonic() - st, 2), flush=True)
        dump(
            path / "recipe.json",
            dict(
                train=tr,
                valid=val,
                test=te,
                base=len(x),
                jitter=len(X),
                choices=gates,
                recipes=recipes,
                plan=sha(ROOT / "chrono_stress_plan.json"),
                sha256={
                    p.name: sha(p) for p in [path / "advisory.joblib", *sorted(path.glob("*.txt"))]
                },
            ),
            True,
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, PLAN["targets"]))
