"""Does a shifted-boundary ranker benefit from cross-fitted block and topic classes?"""

from chron_train3 import *
from datasets3 import BRIEF
from jitter3 import matrix
from features3 import upstream
from combine3 import pergroup
from supported3 import merge, TRIALS
from concurrent.futures import ProcessPoolExecutor

CTX = read(ROOT / "shift_context_plan.json")
DEST = ROOT / "shift_context"
KEYS_PLUS = {
    k: a for k, a in BRIEF.items() if k in ("role", "topic", "rprofile", "rdelta", "rcontext")
}


def source(scope, tr, v):
    src = upstream(tr, v) if scope == "loeo" else profiles(tr, v)
    assert src[3] == tuple(u for u in tr if u != v)
    return src


def contextualize(tr, v, prof, rows, x, names):
    d = cross(v, "jitter", tr, write=False, rows=rows, profiles_override=prof)
    extra = np.column_stack([d[k][:, sel] for k, sel in KEYS_PLUS.items()])
    new = names + tuple(f"{k}_{i}" for k, sel in KEYS_PLUS.items() for i in sel)
    assert x.shape[1] == 329 and extra.shape[1] == 64 and len(new) == 393
    return np.column_stack([x, extra]), new


def prepare(tr, scope):
    arrays = []
    lab = []
    sizes = []
    for v in tr:
        prof = source(scope, tr, v)
        gold = refs(v)
        for variant in JIT["train"]:
            q, x, nm = matrix(v, "many_" + variant, False)
            a, cols = contextualize(tr, v, prof, q, x, nm)
            for row, sl in slices(q):
                g = gold[row["j"]]
                if g["status"] != "B":
                    continue
                labels = {t: y for t, y in zip(g["t"], g["g"]) if y > 0}
                b = [labels.get(t, 0) for t in row["t"]]
                if max(b) == 0:
                    continue
                arrays.append(a[sl])
                lab.extend(b)
                sizes.append(len(b))
    data = np.vstack(arrays)
    y = np.asarray(lab, dtype="i4")
    g = np.array(sizes)
    assert len(data) == len(y) == sum(sizes)
    X, Y, G, C, _ = augmented_train(tr, "plain")
    assert (
        np.array_equal(data[:, :329], X)
        and np.array_equal(y, Y)
        and np.array_equal(g, G)
        and cols[:329] == C
    )
    return data, y, g, cols


def target(tr, te, v, scope):
    if scope == "loeo":
        q, x, nm = matrix(v, "many_auto" if te == v else "many_dev_auto", False)
    else:
        if te != v:
            q, x, nm = dev_shift(te, v)
        else:
            q = read(OUT(te) / "candidates.json")
            sig = dict(np.load(ROOT / f"signals/{v}.npz"))
            _, _, a, b = content(v)
            x, nm = combined_matrix(assemble(v, q, "rolling", sig, (a, b), False))
    xx, cols = contextualize(tr, v, source(scope, tr, v), q, x, nm)
    return q, xx, cols


def baseline(te, scope, q):
    raw = []
    perturb = []
    if scope == "loeo":
        for tag in CTX["groups"]:
            base = ROOT / "models"
            bag = "bag/binary_gist"
            if tag != "original":
                base = base / ("repeat_" + tag)
                bag = "repeat_" + tag + "/bag"
            pp = base / "jitter/plain" / te
            with np.load(pp / "scores.npz") as z:
                assert np.array_equal(z["test_t"], flat(q))
                s = pergroup(q, np.mean([pergroup(q, y.astype("f8")) for y in z["test"]], 0))
            rows, r = merge(te, bag, TRIALS["extended"][0], 0.5)
            assert np.array_equal(flat(q), flat(rows))
            a = pergroup(q, r.astype("f8"))
            with np.load(ROOT / f"verification/seed/{tag}/{te}.npz") as z:
                assert np.max(abs(0.5 * (a + s) - z["trees"])) < 1.0e-5
            raw.append(a)
            perturb.append(s)
    else:
        with np.load(OUT(te) / "predictions.npz") as z:
            assert np.array_equal(z["t"], flat(q))
            for tag in CTX["groups"]:
                raw.append(z[tag + "_orig"])
                perturb.append(z[tag + "_shift"])
    return np.stack(raw), np.stack(perturb)


def runjob(job):
    scope, te = job
    tr, val = split(te) if scope == "loeo" else windows(te)
    path = DEST / scope / te
    path.mkdir(parents=True, exist_ok=True)
    st = time.monotonic()
    with threadpool_limits(limits=1):
        X, Y, G, C = prepare(tr, scope)
        val_q, V, names = target(tr, te, val, scope)
        q, T, cols = target(tr, te, te, scope)
        assert names == cols == C and X.shape[1] == 393 and len(np.unique(flat(q))) == len(T)
        raw, j = baseline(te, scope, q)
        score = valfunc(val, val_q)
        args = dict(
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
        preds = []
        recipes = {}
        print(
            "ready", scope, te, len(X), len(V), len(T), round(time.monotonic() - st, 2), flush=True
        )
        for tag in CTX["groups"]:
            rng = SEEDBANK[tag][:2]
            scores = []
            for k, model in enumerate(JIT["models"]):
                for i, seed in enumerate(rng):
                    rank = model == "lambda"
                    config = dict(args, seed=seed, objective="lambdarank" if rank else "binary")
                    if rank:
                        config.update(label_gain=[0, 1, 3], lambdarank_truncation_level=6)
                    name = f"{tag}_{2 * k + i}.txt"
                    spec = build_tree(
                        path / name,
                        config,
                        X,
                        Y if rank else (Y > 0).astype(int),
                        C,
                        G if rank else None,
                        JIT["early_stop_rounds"],
                        V,
                        score,
                    )
                    recipes[name] = spec
                    m = lgb.Booster(model_file=str(path / name))
                    point = m.predict(T, num_threads=1, raw_score=True).astype("f4").astype("f8")
                    scores.append(pergroup(q, point))
            preds.append(pergroup(q, np.mean(scores, 0)))
            print(scope, te, tag, round(time.monotonic() - st, 2), flush=True)
        save(path / "scores.npz", t=flat(q), base=raw, prior=j, new=np.stack(preds))
        dump(
            path / "chosen.json",
            dict(
                scope=scope,
                test=te,
                valid=val,
                train=tr,
                fit=len(X),
                columns=len(C),
                n=len(T),
                settings=recipes,
                plan=sha(ROOT / "shift_context_plan.json"),
            ),
            True,
        )


if __name__ == "__main__":
    jobs = [
        (scope, v)
        for scope in CTX["stages"]
        for v in (VERS if scope == "loeo" else PLAN["targets"])
    ]
    with ProcessPoolExecutor(14) as pool:
        list(pool.map(runjob, jobs))
