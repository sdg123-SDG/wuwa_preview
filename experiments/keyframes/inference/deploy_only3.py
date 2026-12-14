"""Stand-alone, label-blocked compact ranking replay.
Read only E1/E2 outputs, unsupervised per-second caches, public taxonomy and packaged E3 parameters.
"""

from base3 import *
from datasets3 import Group
from features3 import static, cross
from extra3 import content, rel_card
from pixels3 import ph
from metrics3 import ham, hdist
from jitter_data3 import union, schedule
from jitter3 import KEYS
from jitter_net3 import Net, neural_pred, tensors, opts, torch
from need3 import features as need_features, gate_predict
from supported3 import robust_orders, pergroup
import joblib, lightgbm as lgb
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import argparse, gzip, time

DEST = ROOT / "release"


def allow_inputs():
    accessed = set()

    def guard(event, args):
        if event != "open" or not isinstance(args[0], (bytes, str)):
            return
        x = os.fsdecode(args[0])
        if not x.startswith(str(PROJECT)):
            return
        rel = os.path.relpath(x, PROJECT)
        if rel.startswith(str(ROOT.relative_to(PROJECT)) + "/"):
            rel = "research/keyframes_20261212/" + rel[len(str(ROOT.relative_to(PROJECT))) + 1 :]
        if rel.endswith((".py", ".pyc", ".so", ".pth")) or rel.startswith(".venv/"):
            return
        if rel == "data/annotations/ocr_info/labels.json":
            return
        if rel.startswith(
            (
                "data/annotations/",
                "data/datasets/",
                "data/experiments/",
                "data/predictions/",
                "research/progressive_ocr_20261209/",
            )
        ) or any(
            t in rel
            for t in (
                "keyframes_20261212/reference/",
                "keyframes_20261212/layout/",
                "keyframes_20261212/history/",
                "keyframes_20261212/models/",
                "keyframes_20261212/tables/",
                "keyframes_20261212/pred/",
                "keyframes_20261212/scores/",
                "keyframes_20261212/verification/",
                "keyframes_20261212/need/",
                "keyframes_20261212/features/",
                "keyframes_20261212/extra/",
                "keyframes_20261212/cross/",
                "keyframes_20261212/support/",
            )
        ):
            raise RuntimeError("Read blocked in stand-alone replay: " + rel)
        if not (str(DEST) + "/" in x and not "/weights/" in x):
            accessed.add(rel)

    sys.addaudithook(guard)
    return accessed


def generate(v, manifest):
    h = ph(v)
    hh = {i: f"{int(x):016x}" for i, x in enumerate(h)}
    n = len(h)
    src = UP / f"deliver/v{v}"
    chapter = read(src / "chapters.json")
    m = read(src / "manifest.json")
    assert (
        m["train"] == manifest["train"] and m["valid"] == manifest["validation"] and v == m["test"]
    )
    assert chapter[0]["start"] == 0 and chapter[-1]["end_exclusive"] == n
    combined = []
    batches = defaultdict(list)
    for j, c in enumerate(chapter):
        a, b = c["start"], c["end_exclusive"]
        assert c["index"] == j + 1 and (j == 0 or a == chapter[j - 1]["end_exclusive"])
        r, _, raw = union(hh, n, v, j, a, b)
        combined.append(r)
        for mode in manifest["schedules"]:
            z = schedule(hh, n, a, b, mode) or list(zip(raw["t"], raw["cut"]))
            batches[mode].append(dict(raw, t=[t for t, k in z], cut=[k for t, k in z]))
    return chapter, combined, batches


def assemble(v, q, mode, signals, txt, categories):
    a = static(v, mode, write=False, rows=q)
    u = flat(q)
    a.update({k: x[u] for k, x in signals.items()})
    a.update(rel_card(v, q, signals, *txt))
    if categories:
        a.update(cross(v, mode, split(v)[0], force=True, rows=q, write=False))
    return Group((v,), q, a)


def combined_matrix(d):
    names = []
    vals = []
    for k, j in KEYS.items():
        vals.append(d.parts[k][:, j])
        names.extend(f"{k}_{p}" for p in j)
    return np.column_stack(vals), tuple(names)


def first_stage(v, batches, union_rows, info, path, sig, txt):
    trees = [lgb.Booster(model_file=str(path / f"binary_{i}.txt")) for i in range(info["bag"])]
    bins = defaultdict(list)
    for name, q in batches.items():
        d = assemble(v, q, name, sig, txt, True)
        if name == "auto":
            aux = gate_predict(joblib.load(path / "advisory.joblib"), need_features(d))
        x, feat = d.matrix("gist")
        assert all(tuple(m.feature_name()) == feat for m in trees)
        raw = np.mean([m.predict(x, raw_score=True, num_threads=1).astype("f4") for m in trees], 0)
        for t, point in zip(d.t, pergroup(q, raw.astype("f8"))):
            bins[int(t)].append(point)
    t = flat(union_rows)
    assert len(t) == len(bins) and set(t) == set(bins)
    means = np.array(
        [np.mean(bins[i]) - info["unseen_penalty"] * (1 - len(bins[i]) / len(batches)) for i in t]
    )
    return pergroup(union_rows, means), aux, np.array([len(bins[i]) for i in t])


def stable_components(v, q, spec, path, sig, txt, only_trees=False):
    d = assemble(v, q, "many_auto", sig, txt, False)
    x, names = combined_matrix(d)
    scores = []
    for i in range(spec["shift"]):
        m = lgb.Booster(model_file=str(path / f"shift_{i}.txt"))
        assert tuple(m.feature_name()) == names
        p = m.predict(x, num_threads=1, raw_score=True).astype("f4").astype("f8")
        scores.append(pergroup(q, p))
    j = pergroup(q, np.mean(scores, axis=0))
    if only_trees:
        return j, None
    with np.load(path / "normalizer.npz") as z:
        assert tuple(z["names"]) == names
        xn = np.clip((x - z["mu"]) / z["sd"], -4, 4)
    tensor = tensors(d.lengths, xn)
    net = Net(**spec["attention"])
    preds = []
    for i in range(spec["networks"]):
        net.load_state_dict(
            torch.load(path / f"attention_{i}.pt", map_location="cpu", weights_only=True)
        )
        preds.append(neural_pred(net, tensor))
    return j, pergroup(q, np.mean(preds, 0).astype("f8"))


def replay(v, only_trees=False):
    opts("cpu")
    start = time.monotonic()
    out = DEST / ("inferred_trees" if only_trees else "inferred") / f"v{v}"
    path = DEST / f"weights/{v}"
    seen = allow_inputs()
    info = read(path / "model.json")
    tr, val = split(v)
    assert tuple(info["train"]) == tr and val == info["validation"] and info["episode"] == v
    for k, digest in info["files"].items():
        if only_trees and k.endswith((".pt", ".npz")):
            continue
        assert sha(path / k) == digest
    with threadpool_limits(limits=1):
        chapters, q, batches = generate(v, info)
        signals = dict(np.load(ROOT / f"signals/{v}.npz"))
        _, _, tok, sub = content(v)
        txt = (tok, sub)
        a, advice, count = first_stage(v, batches, q, info, path, signals, txt)
        j, l = stable_components(v, q, info, path, signals, txt, only_trees)
        scores = dict(trees=0.5 * a + 0.5 * j)
        if not only_trees:
            scores["full"] = 0.5 * a + 0.25 * j + 0.25 * l
        decisions = {}
        for name, s in scores.items():
            ids = robust_orders(v, q, s, info["mmr"], info["min_gap"])
            decisions[name] = [[r["t"][i] for i in ids[r["j"]]] for r in q]
    proposals = []
    for i, (r, c) in enumerate(zip(q, chapters)):
        assert all(
            len(set(decisions[name][i])) == len(decisions[name][i]) == min(3, len(r["t"]))
            for name in scores
        )
        proposals.append(
            dict(
                r,
                topic=c["topic"],
                topic_id=c["topic_id"],
                top={name: decisions[name][i] for name in scores},
                keep=bool(advice["mix"][i] >= info["abstain_gate"]),
                screen_score=float(advice["mix"][i]),
                budget=int(1 + (advice["count"][i] >= info["count"]).sum()),
                count_scores=advice["count"][i].tolist(),
            )
        )
    dump(out / "selections.json", proposals)
    optional = {} if only_trees else {"attention": l}
    save(out / "scores.npz", t=flat(q), seed_bag=a, jitter=j, support=count, **optional, **scores)
    duration = float(time.monotonic() - start)
    log = dict(
        test=v,
        train=tr,
        validation=val,
        chapters=len(q),
        candidates=len(a),
        seconds=duration,
        inputs=sorted(seen),
    )
    dump(out / "log.json", log, True)
    print(v, len(q), len(a), round(duration, 2), flush=True)
    return log


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", nargs="+", default=VERS)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--trees-only", action="store_true")
    a = p.parse_args()
    if a.jobs == 1 and len(a.episodes) == 1:
        replay(a.episodes[0], a.trees_only)
    else:
        with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
            res = list(pool.map(replay, a.episodes, [a.trees_only] * len(a.episodes)))
        if tuple(a.episodes) == VERS:
            dump(
                DEST / ("inferred_trees" if a.trees_only else "inferred") / "manifest.json",
                res,
                True,
            )


if __name__ == "__main__":
    main()
