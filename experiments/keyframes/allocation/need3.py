"""Exploratory separate tasks: A vs B (recorded no-image vs picked), and number clipped at three in B."""

from deployed3 import *
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
import joblib


def features(d):
    out = defaultdict(list)
    p = d.parts
    xx = d.matrix("gist")[0]
    for r, k in slices(d.q):
        t = np.array(r["t"])
        n = len(t)
        l = r["end"] - r["start"]
        topic = p["topic"][k, :13].mean(0)
        votes = np.bincount(p["topic"][k, :13].argmax(1), minlength=13) / len(t)
        tm = np.array(
            [
                p["position"][k, 20].mean(),
                n,
                l,
                n / l,
                np.log1p(l),
                np.log1p(n),
                np.mean(r["cut"]),
                np.max(np.diff(np.r_[t, r["end"]])),
                np.mean(p["position"][k, 11]),
            ]
        )
        H = ham_for(t, r["v"])
        gg = []
        for b in (7, 12, 18, 22):
            kept = []
            for i in range(n):
                if all(H[i, j] >= b for j in kept):
                    kept.append(i)
            gg.extend([len(kept), len(kept) / n, (H < b).mean()])
        time = np.r_[tm, gg, H.mean(), H.std(), H.max()]
        out["time"].append(time)
        out["topic"].append(np.r_[topic, votes])
        out["short"].append(np.r_[time, topic, votes])
        vv = xx[k]
        out["full"].append(np.r_[time, topic, votes, vv.mean(0), vv.std(0), vv.max(0), vv.min(0)])
    return {k: np.asarray(a, dtype="f4") for k, a in out.items()}


def ham_for(t, v):
    from metrics3 import ham

    return ham(h(v)[t])


def labels(vs):
    rows = [r for v in vs for r in refs(v)]
    return np.array([r["status"] for r in rows]), np.array(
        [min(3, sum(a > 0 for a in r["g"])) for r in rows]
    )


def assess(y, call):
    y = np.asarray(y, bool)
    call = np.asarray(call, bool)
    tp = int((y & call).sum())
    tn = int((~y & ~call).sum())
    fp = int((~y & call).sum())
    fn = int((y & ~call).sum())
    pre = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    rej = tn / max(1, fp + tn)
    return dict(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=pre,
        recall=rec,
        reject=rej,
        balanced=(rec + rej) / 2,
        accuracy=(tp + tn) / len(y),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
    )


def decide(score, y, rec):
    proposals = np.r_[0.0, np.unique(score), 1.00001]
    options = [assess(y, score >= t) for t in proposals]
    win = max(
        (i for i, d in enumerate(options) if d["recall"] >= rec),
        key=lambda i: (options[i]["balanced"], options[i]["recall"], -i),
    )
    if win == 0 and min(score) > 0:
        # Midpoints reduce accidental tie sensitivity. Threshold zero means keep all.
        return 0.0
    return float((score[score < proposals[win]].max(initial=0.0) + proposals[win]) / 2)


def classifier(model):
    if model == "logit":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.025, max_iter=500, class_weight="balanced", random_state=SEED),
        )
    return ExtraTreesClassifier(
        n_estimators=400,
        max_features="sqrt",
        n_jobs=1,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=SEED,
    )


def sizes_model():
    return ExtraTreesClassifier(
        n_estimators=400, min_samples_leaf=3, n_jobs=1, random_state=SEED, max_depth=13
    )


def threshold_count(val, y):
    # Expected number vs ordinal decision, MAE on validation positive chapters only.
    choices = [0.5, 0.4, 0.6, 0.3, 0.7]
    e = [np.abs(1 + (val >= cut).sum(1) - y).mean() for cut in choices]
    return choices[int(np.argmin(e))]


def path_need(v):
    q = ROOT / "need" / v
    q.mkdir(parents=True, exist_ok=True)
    return q


PLAN = {
    "schedule": ("time", "logit"),
    "topic": ("topic", "logit"),
    "short": ("short", "logit"),
    "short_tree": ("short", "tree"),
    "full": ("full", "logit"),
    "full_tree": ("full", "tree"),
}


def gate_predict(bank, F):
    raw = {name: bank[name].predict_proba(F[view])[:, 1] for name, (view, typ) in PLAN.items()}
    raw["mix"] = np.mean([raw[name] for name in ("short", "full_tree", "short_tree")], 0)
    raw["always"] = np.ones(len(raw["mix"]))
    raw["count"] = np.column_stack(
        [bank["count"][i].predict_proba(F["full"])[:, 1] for i in range(2)]
    )
    return raw


def worker(v):
    with threadpool_limits(limits=1):
        tr, val = split(v)
        fit = features(data(tr, tr))
        valid = features(data([val], tr))
        ref = features(data([v], tr))
        auto = features(data([v], tr, "auto"))
        st, n = labels(tr)
        ok = np.isin(st, ["A", "B"])
        b = st == "B"
        sv, nv = labels([val])
        ov = np.isin(sv, ["A", "B"])
        bv = sv == "B"
        assert not (set(tr) & {v, val}) and not (b & ~ok).any()
        bank = {}
        for name, (view, typ) in PLAN.items():
            bank[name] = classifier(typ).fit(fit[view][ok], b[ok])
        bank["count"] = [sizes_model().fit(fit["full"][b], n[b] >= i) for i in (2, 3)]
        folder = path_need(v)
        joblib.dump(bank, folder / "models.joblib", compress=3)
        valid0 = gate_predict(bank, valid)
        thresholds = {}
        for key, s in valid0.items():
            if key == "count":
                continue
            thresholds[key] = {
                p: decide(s[ov], bv[ov], r) for p, r in (("safe", 0.95), ("balance", 0.0))
            }
        thresholds["always"] = {"safe": 0.0, "balance": 0.0}
        limit = threshold_count(valid0["count"][bv], nv[bv])
        dump(
            folder / "thresholds.json",
            dict(
                train=tr,
                valid=val,
                test=v,
                counts=limit,
                thresholds=thresholds,
                A=int((st == "A").sum()),
                B=int((st == "B").sum()),
            ),
            True,
        )
        for part, x in zip(("val", "ref", "auto"), [valid, ref, auto]):
            pred = gate_predict(bank, x)
            save(folder / (part + ".npz"), **pred)
        return v


def need_output(v, part="ref", name="mix", rule="safe"):
    folder = path_need(v)
    d = read(folder / "thresholds.json")
    assert tuple(d["train"]) == split(v)[0] and d["valid"] == split(v)[1] and d["test"] == v
    with np.load(folder / (part + ".npz")) as z:
        s = z[name]
        count = z["count"]
    cut = d["thresholds"][name][rule]
    return dict(
        keep=s >= cut, score=s, cut=cut, count=1 + (count >= d["counts"]).sum(1), posterior=count
    )


def assess_all():
    by = []
    overall = []
    lengths = []
    diagnose = []
    group = []
    for name in list(PLAN) + ["mix", "always"]:
        for rule in ("safe", "balance"):
            rr = []
            ctrl = []
            for v in VERS:
                st, n = labels([v])
                ok = np.isin(st, ["A", "B"])
                b = st == "B"
                d = need_output(v, "ref", name, rule)
                m = assess(b[ok], d["keep"][ok])
                m["auc"] = float(roc_auc_score(b[ok], d["score"][ok]))
                rr.append(m)
                by.append(dict(model=name, rule=rule, v=v, cut=d["cut"], **m))
                if name == "mix" and rule == "safe":
                    for i, r in enumerate(refs(v)):
                        diagnose.append(
                            dict(
                                v=v,
                                start=r["start"],
                                status=r["status"],
                                topic=r["topic"],
                                keep=int(d["keep"][i]),
                                score=d["score"][i],
                                threshold=d["cut"],
                                count=d["count"][i],
                                truth=n[i],
                            )
                        )
                if name == "mix" and rule == "safe":
                    for k in ("always1", "always2", "always3", "model"):
                        pred = np.minimum(
                            d["count"] if k == "model" else int(k[-1]),
                            [len(r["t"]) for r in refs(v)],
                        )
                        tar = n[b]
                        est = pred[b]
                        lengths.append(
                            dict(
                                v=v,
                                model=k,
                                mae=float(np.abs(est - tar).mean()),
                                accuracy=float((est == tar).mean()),
                                n=len(est),
                                mean=float(est.mean()),
                                true=float(tar.mean()),
                                under=float((est < tar).mean()),
                                over=float((est > tar).mean()),
                            )
                        )
            x = summary(rr)
            for k in ("tp", "tn", "fp", "fn"):
                x[k] = sum(a[k] for a in rr)
            overall.append(dict(model=name, rule=rule, **x))
            if name == "mix" or rule == "safe":
                print(
                    name,
                    rule,
                    *[
                        round(x[k], 3)
                        for k in ("tp", "tn", "precision", "recall", "reject", "balanced", "auc")
                    ],
                )
    for a in ("always1", "always2", "always3", "model"):
        ans = {
            k: np.mean([r[k] for r in lengths if r["model"] == a])
            for k in ("mae", "accuracy", "mean", "true", "under", "over")
        }
        group.append(dict(model=a, **ans))
        print(a, "count", round(ans["mae"], 4), round(ans["accuracy"], 3))
    dr = ROOT / "tables" / "need"
    for suffix, rows in [
        ("overall", overall),
        ("per_episode", by),
        ("details", diagnose),
        ("budget_episode", lengths),
        ("budget", group),
    ]:
        write_csv(dr / (suffix + ".csv"), rows)
    dump(dr / "report.json", dict(gate=overall, budget=group), True)


if __name__ == "__main__":
    if "--eval" not in sys.argv:
        with ProcessPoolExecutor(9) as pool:
            print(list(pool.map(worker, VERS)))
    assess_all()
