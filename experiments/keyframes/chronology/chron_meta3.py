"""Temporal second-level models. Use only clean B-marked training chapters for the utility fit."""

from chron_proxy3 import *
import stack_meta3 as sm
import shutil


def training(inner, v, m):
    assert v not in inner and 2 <= len(inner) <= 6 and m in JIT["train"]
    q, x, names = sb.matrix(v, "many_" + m, False)
    e = sm.values(v, m, q)
    scores = sb.load(inner, v, m)
    z, i, _, _ = sm.summarise(v, q, x, names, e, scores, m, inner, False)
    train = []
    labels = []
    gold = refs(v)
    for r, sl in slices(q):
        row = gold[r["j"]]
        fit = row["status"] == "B"
        train.extend([fit] * len(r["t"]))
        if fit:
            selected = {u for u, y in zip(row["t"], row["g"]) if y > 0}
            labels.extend(int(t in selected) for t in r["t"])
    a = np.asarray(train, dtype=bool)
    assert a.sum() == len(labels) and len(z) == len(a)
    return z[a], i[a], np.array(labels, int)


def fitjob(job):
    te, tag = job
    path = stage(tag) / "second" / te
    path.mkdir(parents=True, exist_ok=True)
    tr, val = windows(te)
    start = time.monotonic()
    with threadpool_limits(limits=1):
        sections = []
        for held in tr:
            inner = tuple(v for v in tr if v != held)
            assert set(inner).isdisjoint([te, val, held])
            for variant in JIT["train"]:
                sections.append(training(inner, held, variant))
        Z = np.vstack([s[0] for s in sections])
        index = np.concatenate([s[1] for s in sections])
        lab = np.concatenate([s[2] for s in sections])
        assert len(Z) == len(index) == len(lab) and Z.shape[1] == 131
        seed = sb.CAL_SEEDS[0]
        info = {}
        for count in (6, 99):
            mask = index < count
            x = Z[mask]
            y = lab[mask]
            options = {
                "logistic": sm.make_pipeline(
                    sm.StandardScaler(),
                    sm.LogisticRegression(C=0.02, max_iter=1500, random_state=seed),
                ),
                "extra_trees": sm.ExtraTreesClassifier(
                    n_estimators=290,
                    min_samples_leaf=30,
                    max_features=0.25,
                    max_depth=11,
                    n_jobs=1,
                    random_state=seed,
                ),
            }
            for key, obj in options.items():
                obj.fit(x, y)
                joblib.dump(obj, path / f"{key}_{count}.joblib", compress=3)
            params = dict(
                seed=seed,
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
            mod = lgb.train(params, lgb.Dataset(x, label=y), num_boost_round=90)
            mod.save_model(str(path / f"lightgbm_{count}.txt"))
            info[str(count)] = dict(n=len(y), positive=int(y.sum()), dim=x.shape[1])
        first = sb.basepath(tr)
        meta = read(first / "meta.json")
        assert tuple(meta["train"]) == tr and meta["seeds"] == sb.CAL_SEEDS
        order = []
        for name in sb.PLAN["base"]["objectives"]:
            for s in sb.CAL_SEEDS:
                f = f"{name}_{s}.txt"
                assert sha(first / f) == meta["hashes"][f]
                shutil.copyfile(first / f, path / f)
                order.append(f)
        hashes = {f.name: sha(f) for f in sorted(path.iterdir()) if f.suffix in [".joblib", ".txt"]}
        assert len(hashes) == 10
        dump(
            path / "spec.json",
            dict(
                episode=te,
                train=tr,
                validation=val,
                order=order,
                files=hashes,
                info=info,
                tag=tag,
                plan=sha(ROOT / "chrono_second_plan.json"),
            ),
            True,
        )
    print(te, tag, len(lab), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    assert read(WORK / "distribution/registry.json")["plan"] == sha(
        ROOT / "chrono_second_plan.json"
    )
    with ProcessPoolExecutor(10) as pool:
        list(pool.map(fitjob, [(v, k) for k in POLICY["groups"] for v in PLAN["targets"]]))
