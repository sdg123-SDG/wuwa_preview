"""Reorder only existing displayed items. New outputs only, first three decisions from the lower layers stay immutable."""

from base3 import *
from package3 import publish_bytes
from deploy_only3 import allow_inputs
from deploy_allocation3 import compute
from brief3 import inputs
from metrics3 import h, ham
from scipy.special import logit
from viewer3 import make
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import argparse, time

OUT = ROOT / "ordered"
SOURCE = ROOT / "enhanced"
TAGS = read(ROOT / "allocator_repeat.json")["groups"]


def package(v):
    tr, val = split(v)
    seeds = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}
    path = OUT / "weights" / v
    specs = {}
    for tag in TAGS[1:]:
        folder = ROOT / "rerank_repeats" / tag
        first = folder / "first" / fitname(tr)
        second = folder / "second" / v
        f = read(first / "meta.json")
        s = read(second / "meta.json")
        assert (
            tuple(f["train"]) == tuple(s["train"]) == tr
            and s["test"] == v
            and s["validation"] == val
        )
        assert s["seeds"] == f["seeds"] == seeds[tag][:2]
        order = []
        bank = path / tag
        for key in ["binary", "lambdarank"]:
            for seed in f["seeds"]:
                name = f"{key}_{seed}.txt"
                m = first / name
                assert sha(m) == f["hashes"][name]
                publish_bytes(m, bank / name)
                order.append(name)
        for m in second.iterdir():
            if m.suffix in [".txt", ".joblib"]:
                publish_bytes(m, bank / m.name)
        files = {m.name: sha(m) for m in sorted(bank.iterdir())}
        assert len(files) == 10
        specs[tag] = dict(
            order=order, train=tr, files=files, bytes=sum((bank / n).stat().st_size for n in files)
        )
    info = dict(
        train=tr,
        validation=val,
        episode=v,
        models=specs,
        extra_bytes=sum(z["bytes"] for z in specs.values()),
        base_sha=sha(SOURCE / f"v{v}/chapters.json"),
        base_prob=sha(SOURCE / f"v{v}/probabilities.npz"),
        protocol=sha(ROOT / "shortlist_plan.json"),
    )
    dump(path / "index.json", info, True)
    return info


def by_score(q, y, p, brief, top):
    def z(x):
        return (x - x.mean()) / max(x.std(), 1.0e-5)

    prefix = []
    full = []
    for (r, sl), a, b in zip(slices(q), brief, top, strict=True):
        s = 0.65 * z(y[sl]) + 0.35 * z(logit(np.clip(p[sl], 0.01, 0.99)))
        score = dict(zip(r["t"], s, strict=True))
        prefix.append(sorted(a, key=lambda t: -score[t]))
        full.append(sorted(b, key=lambda t: -score[t]))
    return dict(brief=prefix, full=full)


def run_job(job):
    v, lite = job
    start = time.monotonic()
    tr, val = split(v)
    seen = allow_inputs()
    src = SOURCE / f"v{v}"
    dest = OUT / f"v{v}"
    with threadpool_limits(limits=1):
        q, s, full = inputs(v, ROOT / "consensus")
        prior = read(src / "chapters.json")
        brief = [r["seconds"] for r in prior]
        with np.load(src / "probabilities.npz") as z:
            assert np.array_equal(z["t"], flat(q))
            first = z["values"]
        alone = by_score(q, s, first, brief, full)
        dump(dest / "light_order.json", alone, True)
        if lite:
            return
        bank = OUT / "weights" / v
        spec = read(bank / "index.json")
        assert tuple(spec["train"]) == tr and spec["validation"] == val and spec["episode"] == v
        assert spec["protocol"] == sha(ROOT / "shortlist_plan.json")
        assert (
            sha(src / "chapters.json") == spec["base_sha"]
            and sha(src / "probabilities.npz") == spec["base_prob"]
        )
        probs = [first]
        for tag in TAGS[1:]:
            meta = spec["models"][tag]
            assert all(sha(bank / tag / key) == digest for key, digest in meta["files"].items())
            probs.append(compute(v, q, bank / tag, meta))
        p = np.mean(probs, 0)
        opt = by_score(q, s, p, brief, full)
        dump(dest / "full_order.json", opt["full"], True)
        save(dest / "probability.npz", t=flat(q), values=p)
        rows = []
        records = []
        changed = 0
        for r, sel in zip(prior, opt["brief"], strict=True):
            assert len(sel) == len(set(sel)) == r["count"] and set(sel) == set(r["seconds"])
            changed += int(sel[0] != r["seconds"][0])
            seq = sel + r["backup_seconds"]
            groups = {m["second"]: m for m in r["images"]}
            assert sorted(seq) == sorted(groups)
            hs = ham(h(v)[seq])
            pics = []
            for j, t in enumerate(seq):
                d = int(hs[j, :j].min()) if j else None
                img = dict(
                    groups[t],
                    rank=j + 1,
                    min_hash_distance=d,
                    similar_to_earlier=bool(j > 0 and d < 12),
                )
                assert img["selected"] == (j < len(sel))
                pics.append(img)
                records.append(
                    dict(
                        episode=v,
                        chapter=r["index"],
                        start=r["start"],
                        end_exclusive=r["end_exclusive"],
                        topic=r["topic"],
                        review_no_picture=int(r["review_no_picture"]),
                        **{k: value for k, value in img.items() if k != "screen_information"},
                    )
                )
            rows.append(dict(r, seconds=sel, images=pics))
        dump(dest / "chapters.json", rows, True)
        write_csv(dest / "images.csv", records)
    actual = sorted(k for k in seen if "/ordered/" not in k or "/weights/" in k)
    assert not any(
        w in k
        for w in (
            "/rerank/",
            "/rerank_repeats/",
            "/verification/",
            "/shortlist/",
            "/exposure/",
            "/tables/",
            "/allocation/",
        )
        for k in actual
    )
    report = dict(
        episode=v,
        train=tr,
        validation=val,
        extra_bytes=spec["extra_bytes"],
        images=len(records),
        seconds=rows[-1]["end_exclusive"],
        chapters=len(rows),
        selected=sum(r["count"] for r in rows),
        review=sum(r["review_no_picture"] for r in rows),
        first_changed=changed,
        hash_json=sha(dest / "chapters.json"),
        hash_csv=sha(dest / "images.csv"),
        elapsed=time.monotonic() - start,
        inputs=actual,
    )
    dump(dest / "manifest.json", report, True)
    print(v, len(rows), changed, round(report["elapsed"], 1), flush=True)
    return report


def check():
    rows = []
    for v in VERS:
        p = OUT / f"v{v}"
        base = read(SOURCE / f"v{v}/chapters.json")
        x = read(ROOT / f"shortlist/loeo/{v}.json")["predictions"]
        y = read(p / "chapters.json")
        slim = read(p / "light_order.json")
        assert [r["seconds"] for r in y] == x["mean.brief.order"]
        assert read(p / "full_order.json") == x["mean.full.order"]
        assert all(slim[k] == x["original." + k + ".order"] for k in ("brief", "full"))
        for a, b in zip(y, base, strict=True):
            assert {k: t for k, t in a.items() if k not in ("seconds", "images")} == {
                k: t for k, t in b.items() if k not in ("seconds", "images")
            }
            assert sorted(a["seconds"]) == sorted(b["seconds"])
            keep = lambda r: {
                img["second"]: {
                    k: v0
                    for k, v0 in img.items()
                    if k not in ("rank", "min_hash_distance", "similar_to_earlier")
                }
                for img in r["images"]
            }
            assert keep(a) == keep(b)
        rows.append(
            dict(
                v=v,
                chapters=len(y),
                first_changed=sum(a["seconds"][0] != b["seconds"][0] for a, b in zip(y, base)),
                ok=True,
            )
        )
    assert sum(q["first_changed"] for q in rows) == 38
    dump(ROOT / "verification/ordered.json", rows, True)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--jobs", type=int, default=7)
    a.add_argument("--package", action="store_true")
    a.add_argument("--verify", action="store_true")
    a.add_argument("--light-only", action="store_true")
    arg = a.parse_args()
    if arg.package:
        for v in VERS:
            package(v)
    with ProcessPoolExecutor(arg.jobs, max_tasks_per_child=1) as pool:
        info = list(pool.map(run_job, [(v, arg.light_only) for v in VERS]))
    if arg.light_only:
        return
    total = {
        k: sum(z[k] for z in info)
        for k in ("seconds", "chapters", "selected", "images", "review", "first_changed")
    }
    assert total == dict(
        seconds=34315, chapters=507, selected=1014, images=1521, review=67, first_changed=38
    )
    dump(OUT / "manifest.json", dict(total=total, by_episode=info), True)
    rows = [x for v in VERS for x in readcsv(OUT / f"v{v}/images.csv")]
    write_csv(OUT / "all_frames.csv", rows)
    write_csv(OUT / "brief.csv", [r for r in rows if r["selected"] == "True"])
    make(False, "ordered")
    if arg.verify:
        check()


if __name__ == "__main__":
    main()
