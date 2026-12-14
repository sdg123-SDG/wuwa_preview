"""Portable optional allocation-only extension. Read consensus predictions and calibrated models, no evaluation records."""

from deploy_only3 import *
from package3 import publish_bytes
from stack_meta3 import summarise
from allocator3 import propose
from exposure3 import exposure
from brief3 import inputs
from information3 import screen_words
from viewer3 import make
from collections import Counter

OUT = ROOT / "enhanced"
SRC = ROOT / "consensus"


def export(v):
    tr, val = split(v)
    a = ROOT / "rerank/first" / fitname(tr)
    b = ROOT / "rerank/second" / v
    path = OUT / "weights" / v
    src = read(a / "meta.json")
    meta = read(b / "meta.json")
    assert (
        tuple(src["train"]) == tuple(meta["train"]) == tr
        and meta["test"] == v
        and meta["validation"] == val
    )
    order = []
    sd = read(ROOT / "stack_plan.json")["base"]
    for method in sd["objectives"]:
        for seed in sd["seed"]:
            name = f"{method}_{seed}.txt"
            assert sha(a / name) == src["hashes"][name]
            publish_bytes(a / name, path / name)
            order.append(name)
    for p in sorted(b.iterdir()):
        if p.suffix in (".joblib", ".txt"):
            publish_bytes(p, path / p.name)
    files = {p.name: sha(p) for p in sorted(path.iterdir()) if p.suffix in (".joblib", ".txt")}
    assert len(files) == 10
    spec = dict(
        episode=v,
        train=tr,
        validation=val,
        order=order,
        files=files,
        bytes=sum((path / k).stat().st_size for k in files),
        method="quality_text",
        constraints=sha(ROOT / "allocator_plan.json"),
        source=sha(SRC / f"v{v}/chapters.json"),
    )
    dump(path / "spec.json", spec, True)
    return spec


def compute(v, q, path, spec):
    signal = dict(np.load(ROOT / f"signals/{v}.npz"))
    _, _, a, b = content(v)
    g = assemble(v, q, "many_auto", signal, (a, b), False)
    x, names = combined_matrix(g)
    scores = []
    for name in spec["order"]:
        booster = lgb.Booster(model_file=str(path / name))
        assert tuple(booster.feature_name()) == names
        scores.append(booster.predict(x, raw_score=True, num_threads=1).astype("f4").astype("f8"))
    h = [int(i) for i in ph(v)]
    extra = []
    for r in q:
        u = exposure(r, len(h), h, False)
        w = exposure(r, len(h), h, True)
        ts = np.array(r["t"])
        c = 0.1 * u[:, 0] + 0.9 * w[:, 0]
        extra.append(
            np.column_stack(
                [
                    u[:, 0],
                    w[:, 0],
                    c,
                    u[:, 1:],
                    w[:, 1:],
                    w[:, 0] - u[:, 0],
                    np.minimum(ts % 5, (-ts) % 5),
                    np.log(0.05 + c),
                ]
            )
        )
    A, rank, prior, _ = summarise(
        v,
        q,
        x,
        names,
        np.vstack(extra).astype("f4"),
        np.stack(scores),
        "auto",
        tuple(spec["train"]),
    )
    probs = []
    for i in (6, 99):
        vals = []
        for head in ("logistic", "extra_trees"):
            clf = joblib.load(path / f"{head}_{i}.joblib")
            vals.append(clf.predict_proba(A)[:, 1])
        l = lgb.Booster(model_file=str(path / f"lightgbm_{i}.txt"))
        vals.append(l.predict(A, num_threads=1))
        probs.append(np.mean(vals, 0))
    return np.where(rank < 6, probs[0], probs[1])


def run_one(v):
    tr, val = split(v)
    path = OUT / "weights" / v
    dest = OUT / f"v{v}"
    ts = time.monotonic()
    seen = allow_inputs()
    spec = read(path / "spec.json")
    assert spec["episode"] == v and tuple(spec["train"]) == tr and spec["validation"] == val
    assert spec["constraints"] == sha(ROOT / "allocator_plan.json") and spec["source"] == sha(
        SRC / f"v{v}/chapters.json"
    )
    for k, d in spec["files"].items():
        assert sha(path / k) == d
    with threadpool_limits(limits=1):
        q, y, three = inputs(v, SRC)
        p = compute(v, q, path, spec)
        raw, typed, imp = screen_words(v, tr)
        choices, proof = propose(v, q, y, three, typed, imp, p, methods=("quality_text",))
    rows = read(SRC / f"v{v}/chapters.json")
    images = readcsv(SRC / f"v{v}/images.csv")
    assert choices["base"] == [r["seconds"] for r in rows]
    counts = Counter(x["count"] for x in rows)
    selected = set()
    for i, (r, chosen) in enumerate(zip(rows, choices["quality_text"], strict=True)):
        assert three[i] == [t["second"] for t in r["images"]] and chosen == three[i][: len(chosen)]
        r.update(seconds=chosen, count=len(chosen), backup_seconds=three[i][len(chosen) :])
        for image in r["images"]:
            image["selected"] = image["second"] in chosen
        selected.update(chosen)
    for r in images:
        r["selected"] = str(int(r["second"]) in selected)
    assert len(selected) == 2 * len(rows) and counts == Counter(map(len, choices["quality_text"]))
    dump(dest / "chapters.json", rows, True)
    write_csv(dest / "images.csv", images)
    save(dest / "probabilities.npz", t=flat(q), values=p)
    relevant = sorted(k for k in seen if "/enhanced/" not in k or "/weights/" in k)
    assert not any(
        s in k
        for k in relevant
        for s in (
            "/rerank/",
            "/tables/",
            "/rerank_repeats/",
            "/exposure/",
            "/verification/",
            "/allocation/",
        )
    )
    log = dict(
        episode=v,
        train=tr,
        validation=val,
        method="quality_text",
        solver=proof["quality_text"],
        seconds=rows[-1]["end_exclusive"],
        images=len(images),
        chapters=len(rows),
        selected=len(selected),
        review=sum(int(x["review_no_picture"]) for x in rows),
        sizes=counts,
        elapsed=time.monotonic() - ts,
        json_hash=sha(dest / "chapters.json"),
        csv_hash=sha(dest / "images.csv"),
        inputs=relevant,
    )
    dump(dest / "manifest.json", log, True)
    print(v, len(rows), len(selected), round(log["elapsed"], 2), flush=True)
    return log


def verify():
    info = []
    for v in VERS:
        with np.load(ROOT / f"rerank/second/{v}/auto.npz") as orig:
            p = np.where(orig["index"] < 6, orig["mix_6"], orig["mix_99"])
            with np.load(OUT / f"v{v}/probabilities.npz") as z:
                assert np.array_equal(orig["t"], z["t"])
                err = float(np.max(abs(z["values"] - p)))
        assert err < 1e-5, (v, err)
        q = read(OUT / f"v{v}/chapters.json")
        assert [r["seconds"] for r in q] == read(ROOT / f"allocation/{v}.json")["proposal"][
            "quality_text"
        ]
        info.append(dict(v=v, num=len(p), error=err, selected=sum(r["count"] for r in q)))
    dump(ROOT / "verification/enhanced_replay.json", info, True)
    print("Errors", max(r["error"] for r in info), "picks", sum(z["selected"] for z in info))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--jobs", type=int, default=9)
    arg = p.parse_args()
    if arg.package:
        assert read(ROOT / "tables/allocation_stress/report.json")["eligible"], (
            "Keep exploratory evidence in tables only"
        )
        info = [export(v) for v in VERS]
        dump(OUT / "weights/summary.json", info, True)
    with ProcessPoolExecutor(arg.jobs, max_tasks_per_child=1) as pool:
        logs = list(pool.map(run_one, VERS))
    total = {
        k: sum(x[k] for x in logs) for k in ("seconds", "chapters", "images", "selected", "review")
    }
    dump(OUT / "manifest.json", dict(total=total, by_episode=logs), True)
    rows = [r for v in VERS for r in readcsv(OUT / f"v{v}/images.csv")]
    write_csv(OUT / "all_frames.csv", rows)
    write_csv(OUT / "brief.csv", [x for x in rows if x["selected"] == "True"])
    make(False, "enhanced")
    if arg.verify:
        verify()


if __name__ == "__main__":
    main()
