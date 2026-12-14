"""Read the supplied JPEG files back, compute raw descriptors again and verify the delivery and reference footprints."""

from base3 import *
from pixels3 import pic, pxpath, ph
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import time, gzip, cv2, imagehash
from metrics3 import hdist
from lexicon import norm

cv2.setNumThreads(1)


def check_episode(v):
    st = time.monotonic()
    d = ROOT / f"release/v{v}"
    man = read(d / "manifest.json")
    q = read(d / "chapters.json")
    n = dur(v)
    h = ph(v)
    tr, val = split(v)
    assert tuple(man["train"]) == tr and man["valid"] == val
    assert man["json_hash"] == sha(d / "chapters.json") and man["csv_hash"] == sha(d / "images.csv")
    pre = read(ROOT / "verification/before_light.json")["by_episode"][VERS.index(v)]
    assert man["json_hash"] == pre["json_hash"] and man["csv_hash"] == pre["csv_hash"]
    assert sum(row["count"] for row in q) == 2 * len(q)
    for path, digest in man["inputs"].items():
        assert sha(PROJECT / path) == digest
    auto = layout(v, "auto")
    eq = 0
    ex = 0
    pred = {}
    imgdims = set()
    expected = set()
    nwords = 0
    for j, r in enumerate(q):
        assert r["index"] == j + 1 and (auto[j]["start"], auto[j]["end"]) == (
            r["start"],
            r["end_exclusive"],
        )
        p = r["images"]
        assert len(p) == 3
        assert [x["second"] for x in p if x["selected"]] == r["seconds"]
        assert [x["second"] for x in p if not x["selected"]] == r["backup_seconds"]
        for i, x in enumerate(p):
            t = x["second"]
            assert r["start"] <= t < r["end_exclusive"] and t not in pred
            assert x["rank"] == i + 1 and x["file"] == f"data/frames/{v}/t_{t:06d}.jpg"
            assert x["frame"] == f"/frame/{v}/{t}.jpg" and x["thumb"] == f"/thumb/{v}/{t}.jpg"
            assert x["clock"] == showtime(t)
            m = cv2.imread(str(PROJECT / x["file"]))
            assert m is not None and min(m.shape[:2]) >= 360
            imgdims.add(str(m.shape))
            th = cv2.imread(str(PROJECT / f"web/thumbs/{v}/{t}.jpg"))
            assert th is not None
            ph_new = int(
                str(
                    imagehash.phash(
                        Image.fromarray(cv2.cvtColor(cv2.resize(m, (320, 180)), cv2.COLOR_BGR2RGB))
                    )
                ),
                16,
            )
            d0 = int(hdist(np.uint64(ph_new), h[t]))
            eq += int(d0 == 0)
            ex += int(d0 >= 10)
            expected.add(t)
            pred[t] = x
            if i:
                delta = min(int(hdist(h[t], h[u["second"]])) for u in p[:i])
                assert x["min_hash_distance"] == delta and bool(x["similar_to_earlier"]) == (
                    delta < 12
                )
    with np.load(UP / f"features/isolated/{v}.npz") as a:
        ts = a["t"]
        index = np.cumsum(np.r_[0, np.bincount(ts, minlength=n)])
    with np.load(UP / f"transfer/isolated_counts/{v}/{fitname(tr)}.npz") as z:
        assert tuple(z["train"]) == tr
        lab = z["links"].argmax(1)
    text = read(UP / f"features/isolated/{v}.json")
    with gzip.open(UP / f"deliver/v{v}/blocks.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            z = json.loads(line)
            assert i == z["second"] and z["episode"] == v
            assert len(z["blocks"]) == index[i + 1] - index[i]
            for j, a in enumerate(z["blocks"]):
                idx = index[i] + j
                assert CLASSES[lab[idx]] == a["category"] and norm(text[idx]) == norm(a["text"])
                nwords += 1
            if i in pred:
                expected.remove(i)
                w = pred[i]
                p0 = [
                    b
                    for b in z["blocks"]
                    if b["in_screen_profile"] and b["category"] not in ("无信息", "版本名")
                ]
                assert len(p0) == len(w["screen_information"])
                for a, b in zip(p0, w["screen_information"]):
                    assert (a["text"], a["category"], a["quad_px"], a["index"]) == (
                        b["text"],
                        b["category"],
                        b["box"],
                        b["index"],
                    )
                if w["preview_word"]:
                    assert any(
                        a["text"] == w["preview_word"] and a["category"] == w["preview_type"]
                        for a in p0
                    )
        assert i + 1 == n and not expected and nwords == len(text)
    with np.load(pxpath(v)) as data:
        arrays = [data[k] for k in ("image", "hist", "stat", "edge")]
    for t in range(n):
        d = pic(v, t)
        assert all(np.array_equal(p[t], a) for p, a in zip(arrays, d)), (v, t)
    print(v, n, len(pred), len(text), eq, ex, round(time.monotonic() - st, 1), flush=True)
    return dict(
        v=v,
        seconds=n,
        images=len(pred),
        all_blocks=len(text),
        phash_jpeg_equal=eq,
        phash_jpeg_gap_ge10=ex,
        shapes=sorted(imgdims),
        rank_bytes=sum(p.stat().st_size for p in (ROOT / f"release/weights/{v}").glob("*.txt")),
    )


def main():
    hashes = read(ROOT / "audit/survey.json")["sha256"]
    with ProcessPoolExecutor(9) as pool:
        out = list(pool.map(check_episode, VERS))
    for p, d in hashes.items():
        assert sha(PROJECT / p) == d, p
    dump(
        ROOT / "verification/input_replay.json",
        dict(complete=True, prior_files_unchanged=len(hashes), episodes=out),
        True,
    )
    print("verified", sum(r["seconds"] for r in out), sum(r["images"] for r in out), len(hashes))


if __name__ == "__main__":
    main()
