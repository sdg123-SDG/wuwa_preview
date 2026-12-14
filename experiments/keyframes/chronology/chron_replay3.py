"""Replay all five groups of time-limited fitted trees under inference file restrictions."""

from chron_train3 import *
from chron_automatic3 import guard, TAG, MODES, merge
from deployed3 import top, valid_choices
from supported3 import robust_orders, pergroup
from information3 import screen_words
from brief3 import allocate


def job(te):
    sys.addaudithook(guard)
    with threadpool_limits(limits=1):
        return replay(te)


def replay(te):
    tr, val = windows(te)
    root = OUT(te)
    spec = read(root / "recipe.json")
    assert (tuple(spec["train"]), spec["valid"], spec["test"]) == (tr, val, te)
    assert spec["plan"] == sha(ROOT / "chrono_stress_plan.json")
    for f, digest in spec["sha256"].items():
        assert sha(root / f) == digest
    samples = {}
    groups = {}
    for mode in MODES:
        d = parts(te, tr, TAG + mode)
        samples[mode] = d.matrix("gist")
        groups[mode] = d.q
        if mode == "auto":
            advice = need.gate_predict(joblib.load(root / "advisory.joblib"), need.features(d))
    with np.load(WORK / te / "episodes.npz") as z:
        cuts = z["cuts"]
    hh = phraw(te)
    n = len(hh)
    edges = np.r_[0, cuts, n]
    q = [
        union(hh, n, te, i, int(a), int(b))[0]
        for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))
    ]
    other = read(WORK / te / "ranking/five.json")
    assert np.array_equal(flat(q), flat(other))
    for a, b in zip(q, other, strict=True):
        assert a["t"] == b["t"] and a["start"] == b["start"] and a["end"] == b["end"]
        a["topic"] = b["topic"]
    sig = dict(np.load(ROOT / f"signals/{te}.npz"))
    _, _, info, sub = content(te)
    X, nm = combined_matrix(assemble(te, q, "chrono_union", sig, (info, sub), False))
    for i, r in enumerate(q):
        r.update(
            screen_score=float(advice["mix"][i]),
            count_scores=advice["count"][i].tolist(),
            keep=bool(advice["mix"][i] >= spec["choices"]["gate"]),
            budget=int(1 + (advice["count"][i] >= spec["choices"]["limit"]).sum()),
        )
    outputs = {}
    branches = {}
    for tag in SPEC["sets"]:
        original = [lgb.Booster(model_file=str(root / f"{tag}_binary_{i}.txt")) for i in range(5)]
        predictions = []
        for mode in MODES:
            x, names = samples[mode]
            assert all(tuple(m.feature_name()) == names for m in original)
            y = np.mean(
                [m.predict(x, num_threads=1, raw_score=True).astype("f4") for m in original], 0
            ).astype("f8")
            predictions.append((groups[mode], dict(base=y)))
        rows, s = merge(predictions, "base")
        assert np.array_equal(flat(q), flat(rows))
        branches[tag + "_orig"] = a = pergroup(q, s)
        shift = []
        for i in range(4):
            m = lgb.Booster(model_file=str(root / f"{tag}_shift_{i}.txt"))
            assert tuple(m.feature_name()) == nm
            y = m.predict(X, num_threads=1, raw_score=True).astype("f4").astype("f8")
            shift.append(pergroup(q, y))
        branches[tag + "_shift"] = b = pergroup(q, np.mean(shift, 0))
        branches[tag + "_both"] = 0.5 * (a + b)
    for layer in ["orig", "shift", "both"]:
        branches["ensemble_" + layer] = np.mean(
            [branches[tag + "_" + layer] for tag in SPEC["sets"]], 0
        )
    _, _, imp = screen_words(te, tr, profile_path=rolepath(tr, te))
    for name, s in branches.items():
        sel = top(q, robust_orders(te, q, s, 0.5, 3))
        valid_choices(q, sel)
        outputs[name + "_top"] = sel
        if name.endswith("_both"):
            for mode in ["two", "priority_text"]:
                out = allocate(te, q, s, sel, mode, imp=imp)
                valid_choices(q, out)
                assert sum(map(len, out)) == 2 * len(q)
                outputs[name + "_" + ("brief" if mode == "priority_text" else "two")] = out
    dump(root / "decisions.json", outputs)
    dump(root / "candidates.json", q)
    save(root / "predictions.npz", t=flat(q), **branches)
    print(te, len(q), len(outputs), sum(map(len, outputs["ensemble_both_top"])), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(job, PLAN["targets"]))
