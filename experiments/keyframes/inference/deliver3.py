"""Publish the chosen two-pictures-on-average briefing and fully ranked backup images for each predicted chapter."""

from base3 import *
from brief3 import allocate, inputs
from information3 import screen_words
from deploy_only3 import allow_inputs
from metrics3 import h, ham
from lexicon import norm
from concurrent.futures import ProcessPoolExecutor
import gzip, math

REL = ROOT / "release"


def machine(r):
    # Inline evidence is never repaired using a transcript or a human spelling correction.
    return [
        dict(
            index=int(a["index"]),
            text=a["text"],
            box=a["quad_px"],
            recognition_score=a["recognition_score"],
            category=a["category"],
            category_score=round(a["class_scores"][CLASSES.index(a["category"])], 6),
            layout=a["layout"],
        )
        for a in r["blocks"]
        if a["in_screen_profile"] and a["category"] not in ("无信息", "版本名")
    ]


def words(v, needed):
    out = {}
    with gzip.open(UP / f"deliver/v{v}/blocks.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i not in needed:
                continue
            r = json.loads(line)
            assert r["second"] == i and r["episode"] == v
            out[i] = machine(r)
    assert set(out) == needed
    return out


def highlight(row):
    if not row:
        return None
    valid = [
        x
        for x in row
        if x["recognition_score"] >= 0.8
        and x["category_score"] >= 0.45
        and x["layout"] == "版面文字"
        and x["category"] != "数量"
        and len(norm(x["text"])) >= 2
    ]
    if not valid:
        return None

    def score(x):
        xy = np.array(x["box"])
        area = float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]))
        return x["recognition_score"] * x["category_score"] * (1.0 + np.log1p(area / 1200.0))

    return max(valid, key=score)


def chapter_publish(v, avg=2.0, base=REL, source=REL):
    seen = allow_inputs()
    tr, val = split(v)
    q, scores, triple = inputs(v, source)
    _, _, imp = screen_words(v, tr)
    dest = base / f"v{v}"
    selected = allocate(v, q, scores, triple, "priority_text", budget=round(avg * len(q)), imp=imp)
    memo = words(v, set(sum(triple, [])))
    src = source / f"inferred_trees/v{v}"
    if not src.exists():
        src = source / f"inferred/v{v}"
    with np.load(src / "scores.npz") as z:
        ns = z["support"]
    origin = read(UP / f"deliver/v{v}/chapters.json")
    files = [
        src / "scores.npz",
        src / "selections.json",
        UP / f"deliver/v{v}/chapters.json",
        UP / f"deliver/v{v}/blocks.jsonl.gz",
        source / f"weights/{v}/model.json",
        UP / f"transfer/isolated_counts/{v}/{fitname(tr)}.npz",
    ]
    details = []
    public = []
    for (r, sl), picks, kept, topic in zip(slices(q), triple, selected, origin, strict=True):
        assert (
            r["start"] == topic["start"]
            and r["end"] == topic["end_exclusive"]
            and r["topic"] == topic["topic"]
        )
        assert 1 <= len(kept) <= 3 and picks[: len(kept)] == kept
        hs = ham(h(v)[np.asarray(picks)])
        pics = []
        for j, t in enumerate(picks):
            assert r["start"] <= t < r["end"]
            rel = f"data/frames/{v}/t_{t:06d}.jpg"
            assert (PROJECT / rel).is_file()
            ix = r["t"].index(t)
            dmin = int(hs[j, :j].min()) if j else None
            z = memo[t]
            main = highlight(z)
            item = dict(
                rank=j + 1,
                selected=t in kept,
                second=t,
                clock=showtime(t),
                frame=f"/frame/{v}/{t}.jpg",
                thumb=f"/thumb/{v}/{t}.jpg",
                file=rel,
                pre_rerank_score=round(float(scores[sl][ix]), 7),
                schedules=int(ns[sl][ix]),
                min_hash_distance=dmin,
                similar_to_earlier=bool(j > 0 and dmin < 12),
                preview_word=main["text"] if main else "",
                preview_type=main["category"] if main else "",
                screen_information=z,
            )
            pics.append(item)
            details.append(
                dict(
                    episode=v,
                    chapter=topic["index"],
                    start=r["start"],
                    end_exclusive=r["end"],
                    topic=r["topic"],
                    review_no_picture=int(not r["keep"]),
                    **{k: value for k, value in item.items() if k != "screen_information"},
                )
            )
        rec = dict(
            index=topic["index"],
            start=r["start"],
            end_exclusive=r["end"],
            time=showtime(r["start"]) + "–" + showtime(r["end"]),
            topic=r["topic"],
            topic_id=r["topic_id"],
            review_no_picture=not r["keep"],
            count=len(kept),
            seconds=kept,
            backup_seconds=picks[len(kept) :],
            candidates=len(r["t"]),
            images=pics,
        )
        public.append(rec)
    dump(dest / "chapters.json", public, True)
    write_csv(dest / "images.csv", details)
    info = dict(
        episode=v,
        train=tr,
        valid=val,
        source="automatic E2, no reference boundaries",
        method=("trees" if source == REL else "five_group_trees"),
        schedules=5,
        threshold="adjacent pHash <10 within 3 s",
        soft_penalty=0.5,
        display="priority_text",
        average_budget=avg,
        interval="half-open seconds",
        seconds=public[-1]["end_exclusive"],
        chapters=len(q),
        images=len(details),
        selected=sum(len(p) for p in selected),
        review=sum(int(not r["keep"]) for r in q),
        sizes={str(k): sum(len(p) == k for p in selected) for k in (1, 2, 3)},
        inputs={str(p.relative_to(PROJECT)): sha(p) for p in files},
        json_hash=sha(dest / "chapters.json"),
        csv_hash=sha(dest / "images.csv"),
    )
    dump(dest / "manifest.json", info, True)
    return info


def run_entry(job):
    return chapter_publish(*job)


def all_episodes(avg=2.0, jobs=6, source=REL):
    assert 1.0 <= avg <= 3.0
    root = source if avg == 2.0 else ROOT / "alternate_budget" / source.name / str(avg)
    with ProcessPoolExecutor(jobs, max_tasks_per_child=1) as pool:
        info = list(pool.map(run_entry, [(v, avg, root, source) for v in VERS]))
    images = [r for v in VERS for r in readcsv(root / f"v{v}/images.csv")]
    write_csv(root / "all_frames.csv", images)
    write_csv(root / "brief.csv", [r for r in images if r["selected"] == "True"])
    total = {
        k: sum(m[k] for m in info) for k in ("seconds", "chapters", "images", "selected", "review")
    }
    dump(root / "manifest.json", dict(total=total, by_episode=info), True)
    print(total)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=float, default=2.0)
    p.add_argument("--jobs", type=int, default=6)
    a = p.parse_args()
    all_episodes(a.budget, a.jobs)
