"""Chronological treatment checks, explicit-label screening measurements and replay from weights."""

from chron_automatic3 import *
from chron_inputs3 import boundary
from deep import make_net, forward
from block_score import macro
from screen import map_targets
from episode_score import natural_cuts
from metrics3 import order as rank_order
import order
from scipy.ndimage import gaussian_filter1d


def audit_roles(v, tr):
    g = gold()
    d = transfer.load_video(MODE, v)
    p = np.full(len(g["src"]), -1, dtype=int)
    test = g["v"] == v
    with np.load(rolepath(tr, v)) as z:
        links = z["links"]
    model = joblib.load(rolepath(tr, v).parent / "classifier.joblib")
    assert tuple(model["allowed"]) == tr and "img" not in model["basis"].scale
    _, y = transfer.raw_preds(model, d)
    assert np.array_equal(y.astype("f2"), links)
    for t in np.unique(g["t"][test]):
        rows = np.flatnonzero(test & (g["t"] == t))
        ix = np.flatnonzero(d["t"] == t)
        for i, j in map_targets(g, rows, d["B"][ix]).items():
            p[i] = links[ix[j]].argmax()
    take = test & (g["src"] != "bulk")
    a = g["label"][take]
    y = p[take]
    idx = y >= 0
    return dict(
        v=v,
        n=int(len(y)),
        matched=int(idx.sum()),
        correct=int((a == y).sum()),
        end=macro(a, y),
        conditional=macro(a[idx], y[idx]),
    )


def check_te(te):
    opts("cpu")
    tr, val = windows(te)
    with threadpool_limits(limits=1):
        errors = []
        a = audit_roles(te, tr)
        for v in (*tr, val, te):
            with np.load(rolepath(tr, v)) as z:
                assert (
                    tuple(z["train"]) == tuple(x for x in tr if x != v) and str(z["episode"]) == v
                )
        path = WORK / te
        meta = read(path / "input_spec.json")
        assert (tuple(meta["train"]), meta["val"], meta["test"]) == (tr, val, te)
        x = boundary(tr, te)
        preds = {}
        for key, spec in meta["boundary"]["heads"].items():
            assert spec["chosen"] == min(spec["checks"])[1]
            model = lgb.Booster(model_file=str(path / f"cut_{key}.txt"))
            preds[key] = gaussian_filter1d(model.predict(x, num_threads=1), 1.8)
        score = 0.5 * (preds["all"] + preds["same"] + preds["switch"])
        cuts = natural_cuts(score, tuple(meta["boundary"]["peak"]))
        with np.load(path / f"input_{te}.npz") as z:
            x = torch.from_numpy(z["x"])
        ps = []
        for seed in PLAN["seeds"]:
            conf = read(path / f"asrf_{seed}.json")
            assert tuple(conf["train"]) == tr and conf["val"] == val and conf["test"] == te
            assert conf["best"] == max(conf["checks"], key=lambda r: r["score"])["step"]
            net = make_net(meta["dim"], "asrf")
            net.load_state_dict(
                torch.load(path / f"asrf_{seed}.pt", map_location="cpu", weights_only=True)
            )
            ps.append(forward(net, x)[0])
        p = np.mean(ps, 0)
        decoder = read(path / "topic_spec.json")
        assert decoder["best"] == max(decoder["valid"], key=decoder["valid"].get)
        with np.load(path / "ordering.npz") as z:
            topic = order.infer(p, cuts, dict(z), decoder["best"])
        with np.load(path / "episodes.npz") as z:
            assert np.array_equal(z["cuts"], cuts) and np.array_equal(z["topic"], topic)
            delta_topic = float(np.max(np.abs(z["p"] - p)))
            assert delta_topic < 2e-5
        q, x = collect(te, "ref")
        for refit in (False, True):
            bank = modelbank(te, refit)
            scores = apply_bank(te, q, x, bank)
            root = ROOT / ("forward_refit" if refit else "forward") / te
            with np.load(root / "pred.npz") as z:
                assert np.array_equal(flat(q), z["t"])
                for k, y in scores.items():
                    error = float(np.max(np.abs(y - z[k])))
                    errors.append(error)
                    assert error < 2e-5, (te, k, error)
                    r1 = rank_order(q, y)
                    r2 = rank_order(q, z[k])
                    assert all(np.array_equal(r1[key][:3], r2[key][:3]) for key in r1)
    print(te, a["matched"], a["correct"], delta_topic, max(errors), flush=True)
    return dict(
        release=te,
        train=tr,
        valid=val,
        screen=a,
        topic_error=delta_topic,
        max_rank_error=max(errors),
        reference_replays=len(errors),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(check_te, PLAN["targets"]))
    a = [r["screen"] for r in rows]
    overall = {k: int(sum(z[k] for z in a)) for k in ("n", "matched", "correct")}
    overall.update({k: float(np.mean([z[k] for z in a])) for k in ("end", "conditional")})
    print(overall)
    dump(
        ROOT / "verification/chronological.json", dict(rows=rows, screen=overall, checks=True), True
    )
    write_csv(ROOT / "tables/chronological/blocks.csv", a)
