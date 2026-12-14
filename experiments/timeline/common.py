"""Frozen source locations, splits, reference-only supervision and atomic outputs."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
OLD = ROOT.parent / "progressive_ocr_20261209"
PREP = ROOT.parent / "asrf_from_raw_20261209" / "prepared"
DATA = PROJECT / "data"
RAW = OLD / "pairing/seconds"
REF = DATA / "datasets/ds_task2_final_20261120/level2_ocr_block.npz"
VERS = tuple(f"3.{i}" for i in range(9))
SEED = 20261212
CLASSES = [
    x["name"]
    for x in sorted(
        json.loads((DATA / "annotations/ocr_info/labels.json").read_text())["labels"],
        key=lambda x: x["id"],
    )
]
TOPICS = sorted(
    "待机倒计时 开场与主持 剧情与世界观 主线任务与新区域 新共鸣者与武器 探索玩法与系统 版本活动 系统优化 联动周边 结语片尾 唤取安排 兑换码 服饰外观".split()
)
for directory in (OLD, OLD / "pairing", OLD / "refine", PREP.parent / "ocr_first_20261209"):
    sys.path.append(str(directory))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj, pretty=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False, encoding="utf-8"
    ) as f:
        json.dump(obj, f, ensure_ascii=False, indent=2 if pretty else None, allow_nan=False)
    os.replace(f.name, path)


def save(path, **arrays):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **arrays)
    os.replace(f.name, path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def split(test):
    val = VERS[(VERS.index(test) + 1) % 9]
    return tuple(i for i in VERS if i not in (val, test)), val


def groups():
    plans = {}
    for test in VERS:
        train, val = split(test)
        for v in VERS:
            allowed = tuple(x for x in train if x != v)
            assert not set(allowed) & {test, val, v}
            plans.setdefault(allowed, set()).add(v)
    return {k: sorted(v) for k, v in plans.items()}


def fitname(train):
    return "fit_" + "".join(i[-1] for i in train)


def gold():
    with np.load(REF) as z:
        valid = (
            (z["screen_status"] == "reviewed")
            & np.isin(z["label_source"], ["accept", "edit", "bulk"])
            & np.isin(z["human_label"], CLASSES)
        )
        # Only coordinates, human categories, source flags, and human corrections for evaluation.
        return dict(
            v=np.char.replace(z["video"][valid], "v", ""),
            t=z["rep_t"][valid],
            box=z["X"][valid, :4].copy(),
            label=np.array([CLASSES.index(s) for s in z["human_label"][valid]]),
            src=z["label_source"][valid],
            ident=z["block_id"][valid],
            fixed=z["text_fixed"][valid],
        )


def av_labels(v):
    with np.load(PREP / f"v{v}.npz") as z:
        return (
            z["x"],
            np.array([TOPICS.index(c) for c in z["category"]]),
            z["boundary"].astype(bool),
        )


def visual_input(v, n, enabled=True):
    """Keep identical ablation widths when the frozen optional vision-only features are disabled."""
    if not enabled or os.environ.get("WUWA_PURE", "0") == "1":
        return np.zeros((n, 768), np.float32)
    a = np.load(DATA / f"feat/v{v}/img_clip.npy", mmap_mode="r")
    assert a.shape == (n, 768)
    return a


def frames(v):
    n = 0
    for file in sorted(RAW.glob(f"{v}_*.jsonl")):
        for s in file.open():
            row = json.loads(s)
            assert row["episode"] == v and row["second"] == n
            n += 1
            yield row
    assert n == read(PREP / f"v{v}.json")["seconds"]


def paired(diff):
    d = np.asarray(diff, dtype=float)
    draws = np.random.default_rng(SEED).choice(d, (10000, len(d)), replace=True).mean(1)
    return dict(
        mean=float(d.mean()),
        higher=int((d > 1e-9).sum()),
        same=int((abs(d) <= 1e-9).sum()),
        lower=int((d < -1e-9).sum()),
        ci=np.quantile(draws, [0.025, 0.975]).tolist(),
    )
