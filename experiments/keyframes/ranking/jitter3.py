"""Train against synthetic chapter offsets while respecting which frames were actually selected.
All trial construction is offline. Train only on the seven development episodes."""

from devpolicy3 import *
from datasets3 import BRIEF, ADDITIONAL
from threadpoolctl import threadpool_limits
import lightgbm as lgb
import time

P = read(ROOT / "jitter_plan.json")
KEYS = {
    k: a
    for k, a in {**BRIEF, **ADDITIONAL}.items()
    if k not in ("role", "topic", "rprofile", "rcontext", "rdelta")
}


def matrix(v, mode, support=True):
    q = layout(v, mode)
    t = flat(q)
    cols = []
    names = []
    for folder in ("features", "extra"):
        with np.load(ROOT / f"{folder}/{mode}/{v}.npz") as z:
            assert np.array_equal(z["t"], t)
            for k, j in KEYS.items():
                if k not in z.files:
                    continue
                cols.append(z[k][:, j])
                names.extend(f"{k}_{a}" for a in j)
    if support and mode.startswith("many_"):
        with np.load(ROOT / f"support/{mode}/{v}.npz") as z:
            assert np.array_equal(z["t"], t)
            cols.append(z["x"])
            names.extend(f"support_{j}" for j in range(z["x"].shape[1]))
    return q, np.column_stack(cols), tuple(names)


def augmented_train(tr, variant):
    xs = []
    ys = []
    sizes = []
    records = []
    support = variant == "support"
    for v in tr:
        lab = refs(v)
        for source in P["train"]:
            mode = source if variant == "single" else "many_" + source
            q, x, names = matrix(v, mode, support)
            for r, sl in slices(q):
                m = lab[r["j"]]
                if m["status"] != "B":
                    continue
                positive = {t: g for t, g in zip(m["t"], m["g"]) if g > 0}
                # Only selected frames belonging to this training chapter contribute positive supervision.
                g = np.array([positive.get(t, 0) for t in r["t"]], dtype="i4")
                if g.max() == 0:
                    continue
                xs.append(x[sl])
                ys.append(g)
                sizes.append(len(g))
                records.append((v, source, m["j"], int((g > 0).sum())))
    out = (np.vstack(xs), np.concatenate(ys), np.asarray(sizes), names, records)
    assert len(out[0]) == len(out[1]) == out[2].sum() and out[0].shape[1] == len(names)
    return out


def valfunc(v, q):
    gold = refs(v)
    pairs = match_intervals(q, gold)
    mapping = {i: gold[y] for y, (i, ov) in pairs.items() if gold[y]["status"] == "B"}
    denom = sum(a["status"] == "B" for a in gold)

    def value(pred):
        f = top(q, order(q, pred))
        return float(sum(credit(r, f[i])["n3"] for i, r in mapping.items()) / denom)

    return value


def folder(variant, test, location="jitter"):
    path = ROOT / "models" / location / variant / test
    path.mkdir(exist_ok=True, parents=True)
    return path


def process_jitter(job):
    test, variants = job[:2]
    tr, val = split(test)
    start = time.monotonic()
    location, seeds = job[2:] if len(job) > 2 else ("jitter", P["seeds"])
    with threadpool_limits(limits=1):
        for variant in variants:
            out = folder(variant, test, location)
            suffix = "" if variant == "single" else "many_"
            X, y, groups, names, records = augmented_train(tr, variant)
            vq, V, vnames = matrix(val, suffix + "dev_auto", variant == "support")
            tq, T, tnames = matrix(test, suffix + "auto", variant == "support")
            assert names == vnames == tnames
            score = valfunc(val, vq)
            stats = dict(
                train=tr,
                test=test,
                valid=val,
                variant=variant,
                groups=len(groups),
                samples=len(X),
                positive=int((y > 0).sum()),
                dim=len(names),
                grid=[],
            )
            params = dict(
                learning_rate=0.047,
                num_leaves=12,
                min_data_in_leaf=100,
                max_depth=5,
                verbosity=-1,
                lambda_l2=3.0,
                feature_fraction=0.54,
                bagging_fraction=0.85,
                bagging_freq=1,
                num_threads=2,
                deterministic=True,
                force_col_wise=True,
                max_bin=63,
            )
            preds = defaultdict(list)
            for objective in P["models"]:
                ranking = objective == "lambda"
                ds = lgb.Dataset(
                    X,
                    label=y if ranking else (y > 0).astype(int),
                    group=groups if ranking else None,
                    feature_name=list(names),
                )
                for seed in seeds:
                    kw = dict(params, seed=seed, objective="lambdarank" if ranking else "binary")
                    if ranking:
                        kw.update(label_gain=[0, 1, 3], lambdarank_truncation_level=6)
                    steps = P["early_stop_rounds"]
                    m = lgb.train(kw, ds, num_boost_round=steps[-1])
                    vs = [
                        m.predict(V, num_iteration=e, raw_score=True, num_threads=1) for e in steps
                    ]
                    marks = [score(a) for a in vs]
                    best = int(np.argmax(marks))
                    e = steps[best]
                    m.save_model(str(out / f"{objective}_{seed}.txt"), num_iteration=e)
                    stats["grid"].append(dict(model=objective, seed=seed, epoch=e, val=marks))
                    preds["val"].append(vs[best])
                    preds["test"].append(
                        m.predict(T, num_iteration=e, raw_score=True, num_threads=1)
                    )
            dump(out / "fit.json", stats, True)
            save(
                out / "scores.npz",
                val_t=flat(vq),
                test_t=flat(tq),
                val=np.stack(preds["val"]).astype("f4"),
                test=np.stack(preds["test"]).astype("f4"),
            )
            print(test, variant, len(X), round(time.monotonic() - start, 2), flush=True)
    return test


def score_jitter(test, variant, dev=False, reload=False):
    tr, val = split(test)
    v = val if dev else test
    mode = ("" if variant == "single" else "many_") + ("dev_" if dev else "") + "auto"
    q = layout(v, mode)
    path = ROOT / "models/jitter" / variant / test
    fit = read(path / "fit.json")
    assert tuple(fit["train"]) == tr and fit["valid"] == val and fit["test"] == test
    with np.load(path / "scores.npz") as z:
        field = "val" if dev else "test"
        assert np.array_equal(z[field + "_t"], flat(q))
        raw = z[field]
    if reload:
        _, X, nm = matrix(v, mode, variant == "support")
        new = []
        for a in fit["grid"]:
            model = lgb.Booster(model_file=str(path / (a["model"] + "_" + str(a["seed"]) + ".txt")))
            assert tuple(model.feature_name()) == nm
            new.append(model.predict(X, raw_score=True, num_threads=1))
        err = np.abs(np.stack(new) - raw).max()
        assert err < 1.0e-5, err
    y = np.mean([pergroup(q, s.astype("f8")) for s in raw], 0)
    return q, y


def combine_shift(test, variant, dev=False, blendname="second/pair", coef=0.5, reload=False):
    v = split(test)[1] if dev else test
    trial = "original" if variant == "single" else "extended"
    q, y = score_jitter(test, variant, dev, reload)
    r, a, _, _ = extraction(v, blendname, trial, "medium", dev)
    assert len(q) == len(r) and np.array_equal(flat(q), flat(r))
    z = pergroup(q, y) * (1 - coef) + pergroup(q, a) * coef
    o = robust_orders(v, q, z, 0.5, 0 if variant == "single" else 3)
    return q, z, o, top(q, o)


def report(variants):
    allrows = []
    trials = []
    for variant in variants:
        for coef in (0.0, 0.5, 1.0):
            rows = []
            for test in VERS:
                q, y, o, b = combine_shift(test, variant, coef=coef)
                a = evaluate_auto(test, q, b)
                rows.append(a)
                allrows.append(dict(v=test, variant=variant, original_weight=coef, **a))
            r = aggregate(rows)
            trials.append(dict(variant=variant, original_weight=coef, **r))
            print(
                variant,
                coef,
                r["recovered"],
                r["similar"],
                *[round(r[k], 4) for k in ("n3", "p1", "hit", "distinct", "duplicate")],
            )
    dr = ROOT / "tables" / "jitter"
    write_csv(dr / "per_episode.csv", allrows)
    write_csv(dr / "overall.csv", trials)
    dump(dr / "report.json", trials, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--eval", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("variants", nargs="*", default=["support", "single", "plain"])
    args = p.parse_args()
    if not args.eval:
        assert read(ROOT / "verification/jitter_layouts.json")["plan"] == sha(
            ROOT / "jitter_plan.json"
        )
        with ProcessPoolExecutor(9) as pool:
            print(list(pool.map(process_jitter, [(v, args.variants) for v in VERS])))
    if not args.fit_only:
        report(args.variants)
