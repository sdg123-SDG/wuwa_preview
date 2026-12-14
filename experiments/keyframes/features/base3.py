"""Experiment 3. Offline, nine episode groups. No calls to generative models or stored language features."""

import os, sys, csv, json, hashlib, tempfile
from pathlib import Path
from functools import lru_cache
from collections import Counter, defaultdict

os.environ["WUWA_PURE"] = "1"
os.environ["WUWA_INFER_ONLY"] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def embargo(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    p = str(args[0]).lower()
    if any(
        q in p
        for q in (
            "/pairing/asrf/evaluation.json",
            "img_clip.npy",
            "txt_clip.npy",
            "_text_clip",
            "/data/asr/",
            "/data/assist/",
            "/data/vlm_pilot/",
            "/data/claude_label/",
            "visual_transcripts",
            "/models/chinese-clip",
            "/models/large-v3",
            "/data/pilot/",
        )
    ):
        raise RuntimeError("Excluded evidence: " + p)


sys.addaudithook(embargo)
ROOT = Path(__file__).resolve().parent
UP = ROOT.parent / "progressive_20261212"
sys.path.insert(0, str(UP))
sys.path.append(str(ROOT.parents[1] / "src"))
from common import (
    PROJECT,
    DATA,
    PREP,
    VERS,
    TOPICS,
    CLASSES,
    save,
    read,
    dump,
    sha,
    paired,
    split,
    fitname,
)
import numpy as np

SNAP = DATA / "datasets/ds_task3_20261121"
KF = DATA / "annotations/keyframes"
FROZEN = DATA / "experiments/task3_phase2"
SEED = 20261212


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(f.name, path)


def readcsv(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def phraw(v):
    p = DATA / "ocr" / (v + "_frames.json")
    return {f["t"]: f["phash"] for f in read(p)["frames"]}


def pairs(a, b):
    return [(i, j) for i in range(a) for j in range(i + 1, b)]


def dur(v):
    return read(PREP / f"v{v}.json")["seconds"]


def mt(v, a):
    return f"v{v}|{int(a)}"


@lru_cache(maxsize=12)
def refs(v):
    return read(ROOT / "reference" / (v + ".json"))


@lru_cache(maxsize=20)
def layout(v, mode="ref"):
    return read(ROOT / "layout" / mode / (v + ".json"))


def test_labs(v, clean=False):
    return [r for r in refs(v) if max(r["g"]) > 0 and (not clean or r["status"] == "B")]


def flat(q, key="t"):
    return np.asarray([j for r in q for j in r[key]])


def slices(q):
    cur = 0
    for r in q:
        end = cur + len(r["t"])
        yield r, slice(cur, end)
        cur = end


def rows_to_array(q, key):
    return np.asarray([r[key] for r in q for j in r["t"]])


def showtime(t):
    return f"{t // 60:02d}:{t % 60:02d}"
