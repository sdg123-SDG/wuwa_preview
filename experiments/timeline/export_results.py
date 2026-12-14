"""Write self-contained machine outputs. All evaluation references stay in diagnostics/."""

import csv, gzip, os, tempfile, sys
from common import *
from lexicon import keywords
from concurrent.futures import ProcessPoolExecutor

MODE = "isolated"
PRIMARY = Path("isolated_counts/three/valid")
DEST = ROOT / "deliver"


def posteriors(v, family):
    tr, val = split(v)
    with np.load(ROOT / "transfer" / (MODE + "_" + family) / v / (fitname(tr) + ".npz")) as z:
        assert tuple(z["train"]) == tr and v == str(z["episode"])
        p = z["links"].astype("f8")
        p /= p.sum(1, keepdims=True)
        assert np.isfinite(p).all() and p.shape[1] == 17
        return p


def word_scores(a):
    return np.round(a, 7).tolist()


def handle(v):
    source = ROOT / "joint" / PRIMARY / v
    pred = dict(np.load(source / "scores.npz"))
    dec = ROOT / "order" / PRIMARY / v
    with np.load(dec / "topics.npz") as z:
        labels = z["validation"]
        labels_eq = z["validation_equal"]
    header = read(source / "out.json")
    info = read(dec / "decoder.json")
    tr, val = split(v)
    assert tuple(header["train"]) == tr and tuple(info["train"]) == tr and header["val"] == val
    dst = DEST / ("v" + v)
    dst.mkdir(exist_ok=True, parents=True)
    save(
        dst / "seconds.npz",
        probabilities=pred["p"],
        scores=pred["score"],
        raw=pred["raw"],
        topic=labels,
        equal_topic=labels_eq,
        cuts=pred["natural"],
        equal_cuts=pred["equal"],
        topic_names=TOPICS,
    )
    cuts = pred["natural"]
    sec = len(labels)
    title = pred["p"]
    edges = np.r_[0, cuts, sec]
    chapters = []
    for j, (a, b) in enumerate(zip(edges, edges[1:])):
        k = int(labels[a])
        assert (labels[a:b] == k).all()
        chapters.append(
            dict(
                index=j + 1,
                start=int(a),
                end_exclusive=int(b),
                topic=TOPICS[k],
                topic_id=k,
                mean_class_score=round(float(title[a:b, k].mean()), 6),
                frame=f"/frame/{v}/{(a + b) // 2}.jpg",
            )
        )
    dump(dst / "chapters.json", chapters, True)
    frames = read(ROOT / "reads" / MODE / (v + ".json"))
    candidate = read(ROOT / "reads/isoguarded" / (v + ".json"))
    assert len(frames) == len(candidate) == len(title)
    a = posteriors(v, "counts")
    b = posteriors(v, "graph")
    arr = np.load(ROOT / "features" / MODE / f"{v}.npz")
    tt, sub, lex, confidence = arr["t"], arr["sub"], arr["lex"], arr["local"][:, 10]
    path = dst / "blocks.jsonl.gz"
    tmp = dst / "blocks.jsonl.gz.tmp"
    pos = 0
    edits = 0
    changes = 0
    single = 0
    used = 0
    with (
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", compresslevel=5, fileobj=raw, mtime=0) as zipped,
    ):
        for t, (f, c) in enumerate(zip(frames, candidate, strict=True)):
            assert t == f["second"]
            z = dict(episode=v, second=t, source=f["frame"], blocks=[])
            for j, (q, r) in enumerate(zip(f["blocks"], c["blocks"], strict=True)):
                assert tt[pos] == t and q["quad_px"] == r["quad_px"]
                ix = pos
                pos += 1
                rawtext = q["text"]
                ca = int(a[ix].argmax())
                cb = int(b[ix].argmax())
                single += int("glyph_link" in q)
                changes += int("initial" in q)
                edits += int(rawtext != r["text"])
                chosen = bool(not sub[ix] and confidence[ix] > 0.45)
                used += int(chosen)
                role = "字幕候选" if sub[ix] else "声明候选" if lex[ix, 10] else "版面文字"
                item = dict(
                    index=j,
                    quad_px=q["quad_px"],
                    text=rawtext,
                    recognition_score=round(q["rec_confidence"], 6),
                    layout=role,
                    in_screen_profile=chosen,
                    category=CLASSES[ca],
                    class_scores=word_scores(a[ix]),
                    ensemble_category=CLASSES[cb],
                    ensemble_scores=word_scores(b[ix]),
                )
                if "initial" in q:
                    item["before_track"] = q["initial"]
                if "glyph_link" in q:
                    item["isolated_character_unverified"] = True
                    item["header_index"] = q["parent"]
                if "merged" in q:
                    item["joined_boxes"] = q["merged"]
                if r["text"] != rawtext:
                    item["alternate_reading"] = r["text"]
                z["blocks"].append(item)
            zipped.write(
                (
                    json.dumps(z, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                ).encode("utf8")
            )
    assert len(a) == len(b) == pos == len(tt)
    with gzip.open(tmp, "rt", encoding="utf8") as stream:
        nrows = 0
        count = 0
        for t, s in enumerate(stream):
            f = json.loads(s)
            assert f["second"] == t and f["episode"] == v
            for q in f["blocks"]:
                for key, scores in (
                    ("category", "class_scores"),
                    ("ensemble_category", "ensemble_scores"),
                ):
                    p = q[scores]
                    assert abs(sum(p) - 1.0) < 2e-6 and len(p) == 17
                    assert (
                        q[key] == CLASSES[p.index(max(p))]
                        or max(p) - p[CLASSES.index(q[key])] < 2e-7
                    )
            count += len(f["blocks"])
            nrows += 1
        assert count == pos and nrows == sec
    os.replace(tmp, path)
    meta = dict(
        test=v,
        train=tr,
        valid=val,
        n_seconds=sec,
        n_blocks=pos,
        screen_eligible=used,
        tracking_changes=changes,
        alternate_readings=edits,
        glyph_warnings=single,
        n_chapters=len(chapters),
        decoder=info["winner"],
        boundary_policy=header["winner"],
        role_source="counts",
        neural=header["nets"],
        cut_models=header["streams"],
    )
    dump(dst / "manifest.json", meta, True)
    return meta


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=7) as pool:
        rec = list(pool.map(handle, VERS))
    keys = (
        "n_seconds",
        "n_blocks",
        "screen_eligible",
        "tracking_changes",
        "alternate_readings",
        "glyph_warnings",
        "n_chapters",
    )
    sums = {k: sum(episode[k] for episode in rec) for k in keys}
    dump(
        DEST / "manifest.json",
        dict(episodes=rec, classes=CLASSES, topics=TOPICS, counts=sums, source=PRIMARY.as_posix()),
        True,
    )
    print(sums)
