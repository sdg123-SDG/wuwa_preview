"""A deterministic post-processor for held-out screen, topic, and frame predictions."""

import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import cv2 as cv
import numpy as np
import re, gzip, json, math, sys, hashlib, unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
HOME = Path(__file__).resolve().parent
PROJ = HOME.parents[1]
PRED = HOME.parent / "progressive_20261212" / "deliver"
KEY = HOME.parent / "keyframes_20261212" / "ordered"
read = lambda path: json.loads(path.read_text("utf8"))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
text = lambda w: unicodedata.normalize("NFKC", str(w)).strip()
clean = lambda w: re.sub(r"\s+", "", text(w))
bare = lambda w: re.sub(r"[^一-龥a-zA-Z0-9]", "", w).lower()
cjk = lambda w: len(re.findall("[一-龥]", w))


def sim(x, y):
    x, y = bare(x), bare(y)
    if not x or not y:
        return 0.0
    return SequenceMatcher(None, x, y, autojunk=False).ratio()


def bounded(z):
    return min(1.0, max(0.0, float(z)))


def mean(vals):
    return sum(vals) / max(1, len(vals))


def shorten(z):
    return float(round(float(z), 6))


def serial(data):
    return json.dumps(
        data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def save(path, data):
    s = serial(data)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(s, encoding="utf8")
    tmp.replace(path)


def imgpath(v, t):
    return PROJ / "data" / "frames" / v / f"t_{t:06d}.jpg"


def src_url(v):
    # Only the video identifier enters the result. No manually supplied content title.
    hit = re.search(
        r"^\|\s*" + re.escape(v) + r"\s*\|[^\n]*?\|\s*(BV[A-Za-z0-9]+)\s*\|",
        (PROJ / "说明.md").read_text("utf8"),
        re.M,
    )
    if not hit:
        raise ValueError("No source ID")
    return hit[1]


def corpus(v):
    a = PRED / ("v" + v)
    b = KEY / ("v" + v)
    ma = read(a / "manifest.json")
    mb = read(b / "manifest.json")
    assert ma["test"] == mb["episode"] == v and v not in ma["train"] + mb["train"]
    assert ma["valid"] != v and mb["validation"] != v
    A = read(a / "chapters.json")
    B = read(b / "chapters.json")
    assert len(A) == len(B)
    with gzip.open(a / "blocks.jsonl.gz", "rt", encoding="utf8") as f:
        lines = [json.loads(s) for s in f]
    assert len(lines) == ma["n_seconds"] == mb["seconds"]
    assert all(r["second"] == t and r["episode"] == v for t, r in enumerate(lines))
    blocks = [r["blocks"] for r in lines]
    Q = []
    M = {}
    pos = 0
    for c, k in zip(A, B):
        assert all(
            c[key] == k[key] for key in ("index", "start", "end_exclusive", "topic", "topic_id")
        )
        assert c["start"] == pos and k["index"] == len(Q) + 1
        frames = k["seconds"]
        pos = c["end_exclusive"]
        assert 1 <= len(frames) <= 3 and set(frames) == {
            i["second"] for i in k["images"] if i["selected"]
        }
        q = {
            "id": c["index"],
            "start": c["start"],
            "end": pos,
            "topic": c["topic"],
            "frames": frames,
        }
        Q.append(q)
        for i in k["images"]:
            t = i["second"]
            if t in frames:
                assert c["start"] <= t < pos and t not in M
                M[t] = {
                    "topic_p": c["mean_class_score"],
                    "rank": frames.index(t) + 1,
                    "review": bool(k["review_no_picture"]),
                    "value": i["pre_rerank_score"],
                }
    assert pos == len(blocks)
    digest = {
        str(p.relative_to(PROJ)): sha(p)
        for p in (
            a / "blocks.jsonl.gz",
            a / "chapters.json",
            b / "chapters.json",
            a / "manifest.json",
            b / "manifest.json",
        )
    }
    return Q, blocks, M, digest


QUOTES = re.compile(r"[「『《【“]([^「」『』《》【】“”]{2,19})[」』》】”]")

from functools import lru_cache
import pickle

versions = sorted(
    p.name[1:]
    for p in PRED.glob("v*")
    if (p / "blocks.jsonl.gz").exists() and (KEY / p.name / "chapters.json").exists()
)
cache = HOME / "cache"
cache.mkdir(exist_ok=True)


def dump(f, data):
    t = f.with_suffix(".tmp" + str(os.getpid()))
    with t.open("wb") as h:
        pickle.dump(data, h, 5)
    t.replace(f)


def load(f):
    return pickle.loads(f.read_bytes())


def source(v):
    p = cache / ("base_" + v + ".pkl")
    if p.exists():
        x = load(p)
        if all(sha(PROJ / k) == h for k, h in x[3].items()):
            return x
    Q, B, M, d = corpus(v)
    for bs in B:
        for b in bs:
            b["p"] = b["recognition_score"]
            b["k"] = b["category"]
            b["conf"] = max(b.pop("class_scores"))
            b.pop("ensemble_scores", None)
            b["w"] = clean(b["text"])
            bx = np.array(b["quad_px"])
            b["box"] = (*map(int, bx.min(0)), *map(int, bx.max(0)))
    x = Q, B, M, d
    dump(p, x)
    return x


def parallel(fn, vs=versions, n=6):
    import concurrent.futures

    if n == 1:
        return list(map(fn, vs))
    with concurrent.futures.ProcessPoolExecutor(n) as e:
        return list(e.map(fn, vs))


def warm(v):
    return len(source(v)[0])


if __name__ == "__main__":
    print(versions)
    parallel(warm)
