"""Forward-only transforms, soft target boundary heads and checkpoint selection without scoring any test labels."""

from chron_roles3 import *
from char_pca import TfidfVectorizer, TruncatedSVD, vstack
from series import SCALE, apply
from timebase import delta
from cut_trees import base_features
from cut_advanced import target_v
from episode_score import validate_rule, natural_cuts
from scipy.ndimage import gaussian_filter1d
import lightgbm as lgb


def select_train(vs):
    return [s for v in vs for s in v if s]


def chars(tr, vs, path):
    data = {v: read(UP / "timeline" / MODE / (v + ".json")) for v in vs}
    proj = {v: [] for v in vs}
    for i in [0, 1]:
        vec = TfidfVectorizer(
            analyzer="char",
            ngram_range=(1, 3),
            max_features=7400,
            min_df=5,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
            lowercase=False,
        )
        vec.fit(select_train([data[v][i] for v in tr]))
        xs = {v: vec.transform(data[v][i]) for v in vs}
        svd = TruncatedSVD(n_components=112, n_iter=5, random_state=SEED + i)
        svd.fit(vstack([xs[v] for v in tr], format="csr"))
        for v in vs:
            proj[v].append(svd.transform(xs[v]).astype("f4"))
        joblib.dump((vec, svd), path / f"vocab{i}.joblib", compress=2)
    return proj


def temporal(tr, v, text):
    with np.load(PREP / f"v{v}.npz") as z:
        x = z["x"].astype("f4")
    take = ["clock", "layout", "cues", "vnov", "tnov", "basic"]
    with np.load(UP / "timeline" / MODE / (v + ".npz")) as z:
        d = {k: z[k] for k in take}
    d["vnov"][:, :60] = 0
    d["basic"][:, 15:17] = 0
    p, change = role(tr, v)
    data = dict(
        av=np.column_stack([x[:, :180], x[:, 540:591]]),
        position=d["clock"],
        sub=text[0],
        screen=text[1],
        layout=d["layout"],
        cues=d["cues"],
        change=np.column_stack(
            [
                d["vnov"][:, 0::5],
                d["vnov"][:, 1::5],
                d["tnov"][:, 0::5],
                d["tnov"][:, 1::5],
                d["basic"],
            ]
        ),
        roles=np.column_stack((p, change[:, 0::5], change[:, 1::5])),
    )
    gain = np.concatenate([np.full(a.shape[1], SCALE[k], "f4") for k, a in data.items()])
    return np.column_stack(list(data.values())).astype("f4"), gain


def norm_arrays(tr, vs, path):
    text = chars(tr, vs, path)
    x = {}
    for v in vs:
        x[v], gain = temporal(tr, v, text[v])
    train = np.vstack([x[v] for v in tr])
    st = dict(
        mean=train.mean(0, dtype="f8").astype("f4"),
        std=train.std(0, dtype="f8").clip(0.001).astype("f4"),
        gain=gain,
    )
    save(path / "moments.npz", **st)
    for v in vs:
        save(path / f"input_{v}.npz", x=apply(x[v], st))
    return len(gain)


def boundary(tr, v):
    # 'cleanocr' is the label-free baseline. Append only this training window's excluded-episode profiles.
    raw = base_features(MODE, "off", v, tr, "cleanocr")
    p, c = role(tr, v)
    with np.load(UP / "motion" / MODE / (v + ".npz")) as z:
        others = [z[k] for k in ("markers", "recurrence", "changes", "extreme")]
    return np.ascontiguousarray(
        np.column_stack([raw, c, delta(p[:, :17], (8, 26)), *others]), dtype="f4"
    )


def boundary_fit(tr, val, te, path):
    xs = {v: boundary(tr, v) for v in (*tr, val, te)}
    x = np.vstack([xs[v] for v in tr])
    heads = {v: {} for v in [val, te]}
    result = {}
    for j, key in enumerate(["all", "same", "switch"]):
        label = np.concatenate([target_v(v, key, 5.0) for v in tr])
        config = dict(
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
            seed=SEED + 100 * j + int(te[-1]),
            deterministic=True,
            verbosity=-1,
            force_col_wise=True,
        )
        mod = lgb.train(config, lgb.Dataset(x, label=label), num_boost_round=204)
        y = target_v(val, key, 5.0)
        checks = [
            (float(np.mean((mod.predict(xs[val], num_iteration=m, num_threads=1) - y) ** 2)), m)
            for m in [55, 105, 155, 204]
        ]
        best = min(checks)[1]
        result[key] = dict(checks=checks, chosen=best)
        mod.save_model(str(path / f"cut_{key}.txt"), num_iteration=best)
        for v in [val, te]:
            heads[v][key] = gaussian_filter1d(
                mod.predict(xs[v], num_iteration=best, num_threads=1), 1.8
            )
    score = lambda h: 0.5 * (h["all"] + h["same"] + h["switch"])
    rule = validate_rule(val, score(heads[val]))
    for v in (val, te):
        q = score(heads[v])
        c = natural_cuts(q, rule)
        save(path / f"bound_{v}.npz", scores=q, cuts=c, **heads[v])
    return dict(features=x.shape[1], heads=result, peak=rule)


def build(te):
    tr, val = windows(te)
    vs = (*tr, val, te)
    path = WORK / te
    path.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        dim = norm_arrays(tr, vs, path)
        conf = boundary_fit(tr, val, te, path)
    dump(
        path / "input_spec.json",
        dict(
            train=tr,
            val=val,
            test=te,
            dim=dim,
            boundary=conf,
            plan=sha(ROOT / "prospective_plan.json"),
        ),
        True,
    )
    print(te, tr, val, dim, conf["features"], conf["peak"], flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(build, PLAN["targets"]))
