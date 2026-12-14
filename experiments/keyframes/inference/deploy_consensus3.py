"""Independent CPU replay for the equal-weight tree ensembles. No label access in prediction."""

from deploy_only3 import *
from package3 import publish_bytes
from deliver3 import all_episodes
from viewer3 import make

OUT = ROOT / "consensus"


def export(v):
    tr, val = split(v)
    target = OUT / "weights" / v
    info = read(DEST / f"weights/{v}/model.json")
    spec = read(ROOT / "consensus_plan.json")
    seedlist = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}
    for tag in spec["groups"]:
        group = seedlist[tag]
        for i, seed in enumerate(group):
            key = (
                f"bag_members/binary_gist_{seed}"
                if tag == "original"
                else f"repeat_{tag}/tree_{seed}"
            )
            path = ROOT / f"models/{key}/{v}/tree.txt"
            m = read(ROOT / f"scores/{key}/{v}.json")
            assert (
                m["test"] == v
                and tuple(m["train"]) == tr
                and m["validation"] == val
                and m["options"]["seed"] == seed
            )
            publish_bytes(path, target / tag / f"binary_{i}.txt")
        source = (
            ROOT / "models" / ("" if tag == "original" else "repeat_" + tag) / f"jitter/plain/{v}"
        )
        a = read(source / "fit.json")
        assert a["test"] == v and tuple(a["train"]) == tr and a["valid"] == val
        assert [z["seed"] for z in a["grid"]] == group[:2] * 2
        for j, x in enumerate(a["grid"]):
            publish_bytes(source / f"{x['model']}_{x['seed']}.txt", target / tag / f"shift_{j}.txt")
    publish_bytes(DEST / f"weights/{v}/advisory.joblib", target / "advisory.joblib")
    files = sorted(p for p in target.rglob("*") if p.is_file() and p.name != "model.json")
    assert len(files) == 46 and len([p for p in files if p.suffix == ".txt"]) == 45
    meta = {
        k: info[k]
        for k in (
            "episode",
            "train",
            "validation",
            "schedules",
            "mmr",
            "min_gap",
            "unseen_penalty",
            "abstain_gate",
            "count",
            "advisory_bytes",
        )
    }
    meta.update(
        component="five_group_trees",
        seeds={k: seedlist[k] for k in spec["groups"]},
        bag=5,
        shift=4,
        weights=[0.5, 0.5],
        files={str(p.relative_to(target)): sha(p) for p in files},
        rank_bytes=sum(p.stat().st_size for p in files if p.suffix == ".txt"),
    )
    dump(target / "model.json", meta, True)
    return meta


def all_groups(v, batches, q, info, path, sig, txt):
    cols = {}
    gate = None
    for name, seq in batches.items():
        d = assemble(v, seq, name, sig, txt, True)
        if name == "auto":
            gate = gate_predict(joblib.load(path / "advisory.joblib"), need_features(d))
        x, nm = d.matrix("gist")
        cols[name] = (d.t, x, nm)
    m = assemble(v, q, "many_auto", sig, txt, False)
    X, shiftname = combined_matrix(m)
    values = []
    u = flat(q)
    votes = np.full((len(q), 5, 3), -1, int)
    for j, group in enumerate(info["seeds"]):
        p = path / group
        trees = [lgb.Booster(model_file=str(p / f"binary_{i}.txt")) for i in range(info["bag"])]
        bins = defaultdict(list)
        for name, seq in batches.items():
            t, x, nm = cols[name]
            assert all(tuple(d.feature_name()) == nm for d in trees)
            a = np.mean(
                [model.predict(x, num_threads=1, raw_score=True).astype("f4") for model in trees], 0
            )
            for s, points in zip(t, pergroup(seq, a.astype("f8")), strict=True):
                bins[int(s)].append(points)
        assert set(u) == set(bins)
        z = np.asarray(
            [
                np.mean(bins[i]) - info["unseen_penalty"] * (1 - len(bins[i]) / len(batches))
                for i in u
            ]
        )
        count = np.array([len(bins[i]) for i in u])
        shifts = []
        for i in range(info["shift"]):
            bst = lgb.Booster(model_file=str(p / f"shift_{i}.txt"))
            assert tuple(bst.feature_name()) == shiftname
            a = bst.predict(X, num_threads=1, raw_score=True).astype("f4").astype("f8")
            shifts.append(pergroup(q, a))
        y = 0.5 * pergroup(q, z) + 0.5 * pergroup(q, np.mean(shifts, 0))
        values.append(y)
        orders = robust_orders(v, q, y, info["mmr"], info["min_gap"])
        for i, r in enumerate(q):
            votes[i, j, : len(orders[i])] = [r["t"][k] for k in orders[i]]
    return np.stack(values), gate, count, votes


def infer(v):
    opts("cpu")
    start = time.monotonic()
    out = OUT / "inferred_trees" / f"v{v}"
    path = OUT / f"weights/{v}"
    seen = allow_inputs()
    info = read(path / "model.json")
    tr, val = split(v)
    assert tuple(info["train"]) == tr and val == info["validation"] and info["episode"] == v
    for p, h0 in info["files"].items():
        assert sha(path / p) == h0
    with threadpool_limits(limits=1):
        chapters, q, batches = generate(v, info)
        sig = dict(np.load(ROOT / f"signals/{v}.npz"))
        _, _, a, b = content(v)
        scores, advice, ns, votes = all_groups(v, batches, q, info, path, sig, (a, b))
        y = scores.mean(0)
        ids = robust_orders(v, q, y, info["mmr"], info["min_gap"])
    proposals = []
    votes_rows = []
    for i, (r, c) in enumerate(zip(q, chapters, strict=True)):
        p = [r["t"][k] for k in ids[i]]
        assert len(set(p)) == 3
        proposals.append(
            dict(
                r,
                topic=c["topic"],
                topic_id=c["topic_id"],
                top={"trees": p},
                keep=bool(advice["mix"][i] >= info["abstain_gate"]),
                screen_score=float(advice["mix"][i]),
                budget=int(1 + (advice["count"][i] >= info["count"]).sum()),
                count_scores=advice["count"][i].tolist(),
            )
        )
        votes_rows.append(
            dict(
                episode=v,
                chapter=i + 1,
                first=p[0],
                first_support=int((votes[i, :, 0] == p[0]).sum()),
                unique_first=len(set(votes[i, :, 0].tolist())),
                unique_top3=len(set(votes[i].flatten().tolist())),
                votes_for_each=" ".join(str(int((votes[i] == t).sum())) for t in p),
                seconds=" ".join(map(str, p)),
            )
        )
    dump(out / "selections.json", proposals)
    save(out / "scores.npz", t=flat(q), support=ns, trees=y, component=scores, top3=votes)
    write_csv(out / "agreement.csv", votes_rows)
    log = dict(
        test=v,
        train=tr,
        validation=val,
        chapters=len(q),
        candidates=len(y),
        seconds=time.monotonic() - start,
        inputs=sorted(seen),
    )
    dump(out / "log.json", log, True)
    print(v, len(q), len(y), round(log["seconds"], 2), flush=True)
    return log


def verify():
    spec = read(ROOT / "consensus_plan.json")
    summary = []
    votes = []
    for v in VERS:
        t = OUT / f"inferred_trees/v{v}"
        f = read(t / "selections.json")
        a = read(ROOT / f"verification/consensus/{v}.json")
        assert [r["top"]["trees"] for r in f] == a["trees"]
        with np.load(t / "scores.npz") as z:
            errors = []
            for i, name in enumerate(spec["groups"]):
                with np.load(ROOT / f"verification/seed/{name}/{v}.npz") as p:
                    assert np.array_equal(p["t"], z["t"])
                    errors.append(float(abs(p["trees"] - z["component"][i]).max()))
            with np.load(ROOT / f"verification/consensus/{v}.npz") as p:
                errors.append(float(abs(p["trees"] - z["trees"]).max()))
        assert max(errors) < 3.0e-5, (v, errors)
        votes += readcsv(t / "agreement.csv")
        summary.append(dict(v=v, max_absolute_error=max(errors), n=sum(len(r["t"]) for r in f)))
    write_csv(OUT / "agreement.csv", votes)
    dump(ROOT / "verification/consensus_replay.json", summary, True)
    print("validated", max(x["max_absolute_error"] for x in summary), len(votes))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=7)
    p.add_argument("--package", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.package:
        weights = [export(v) for v in VERS]
        dump(OUT / "weights/summary.json", weights, True)
        print("mean weight bytes", int(np.mean([r["rank_bytes"] for r in weights])))
    with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
        logs = list(pool.map(infer, VERS))
    dump(OUT / "inferred_trees/manifest.json", logs, True)
    all_episodes(2.0, a.jobs, OUT)
    make(False, "consensus")
    if a.verify:
        verify()


if __name__ == "__main__":
    main()
