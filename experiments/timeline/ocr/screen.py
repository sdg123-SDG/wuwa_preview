"""Combine OpenOCR candidate boxes before any contact with reference annotations."""

import collections
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import *


def bounds(block, frame):
    pts = np.asarray(block["quad_px"]) / [frame["width"], frame["height"]]
    return np.concatenate([pts.min(0), pts.max(0)])


def geometry(items, frame):
    return np.asarray([bounds(b, frame) for b in items], dtype="f8").reshape(-1, 4)


def overlap(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.maximum(br - tl, 0).prod(2)
    sa = (a[:, 2:] - a[:, :2]).prod(1)[:, None]
    sb = (b[:, 2:] - b[:, :2]).prod(1)[None]
    return inter / np.maximum(sa + sb - inter, 1e-8), inter / np.maximum(np.minimum(sa, sb), 1e-8)


def nonempty(f):
    return [b for b in f["blocks"] if b["text"].strip()]


def union_frames(*frames):
    primary = frames[0]
    kept = [dict(b) for b in nonempty(primary)]
    for f in frames[1:]:
        additions = nonempty(f)
        if not additions:
            continue
        iou, coverage = overlap(geometry(additions, f), geometry(kept, primary))
        for j, b in enumerate(additions):
            if b["rec_confidence"] < 0.50:
                continue
            if not len(iou[j]) or (iou[j].max() < 0.43 and coverage[j].max() < 0.72):
                kept.append(dict(b))
            else:
                k = int(iou[j].argmax())
                original = kept[k]
                if (
                    iou[j, k] > 0.55
                    and b["rec_confidence"] >= 0.88
                    and b["rec_confidence"] > original["rec_confidence"] + 0.17
                ):
                    kept[k] = dict(original, text=b["text"], rec_confidence=b["rec_confidence"])
    kept.sort(key=lambda b: (min(s[1] for s in b["quad_px"]), min(s[0] for s in b["quad_px"])))
    return dict(primary, blocks=kept)


def map_targets(g, rows, coords):
    assigned = {}
    taken = set()
    for explicit in (True, False):
        refs = rows[(g["src"][rows] != "bulk") == explicit]
        available = np.array([i for i in range(len(coords)) if i not in taken], int)
        if not len(available) or not len(refs):
            continue
        iou, _ = overlap(g["box"][refs], coords[available])
        score = np.where(iou >= 0.5, 1000 + iou, 0)
        left, right = linear_sum_assignment(score, maximize=True)
        for i, j in zip(left, right):
            if score[i, j] > 0:
                assigned[int(refs[i])] = int(available[j])
                taken.add(int(available[j]))
    return assigned


def raw_sets():
    g = gold()
    targets = set(zip(g["v"].tolist(), g["t"].tolist()))
    old = {(v, f["second"]): f for v in VERS for f in frames(v) if (v, f["second"]) in targets}
    higher = {
        (f["episode"], f["second"]): f
        for f in map(json.loads, (OLD / "refine/raw_1280.jsonl").read_text().splitlines())
    }
    high = {(f["episode"], f["second"]): f for f in read(ROOT / "large_reviewed.json")}
    assert set(old) == set(high) == targets and targets <= set(higher)
    return old, higher, high


def build():
    from data import clean

    a, b, c = raw_sets()
    g = gold()
    exp = g["src"] != "bulk"
    results = {}
    for tag, source in (
        ("s960", (a,)),
        ("s1280", (b,)),
        ("s1920", (c,)),
        ("dual", (a, b)),
        ("native", (b, a)),
        ("triple", (a, b, c)),
    ):
        rows = []
        mapping = {}
        n = 0
        contacts = 0
        for v, t in sorted(a):
            f = union_frames(*(r[v, t] for r in source))
            refs = np.flatnonzero((g["v"] == v) & (g["t"] == t))
            links = map_targets(g, refs, geometry(f["blocks"], f))
            mapping.update({i: (n + j, f["blocks"][j]["text"]) for i, j in links.items()})
            n += len(f["blocks"])
            if exp[refs].any():
                contacts += len(f["blocks"])
            rows.append(f)
        paired = np.array([i in mapping for i in range(len(exp))])
        cases = [
            dict(reference=str(g["fixed"][i]), predicted=mapping[i][1] if i in mapping else "")
            for i in np.flatnonzero(g["fixed"] != "")
        ]
        fixed = sum(clean(r["reference"]) == clean(r["predicted"]) for r in cases)
        tally = {c: int((paired & exp & (g["label"] == i)).sum()) for i, c in enumerate(CLASSES)}
        results[tag] = dict(
            matched=int((paired & exp).sum()),
            labeled=int(paired.sum()),
            per_class=tally,
            candidates=contacts,
            words=n,
            corrected_cases=cases,
            exact=fixed,
        )
        dump(ROOT / "scales" / (tag + ".json"), rows)
        print(
            tag,
            results[tag]["matched"],
            n,
            contacts,
            fixed,
            tally["角色"],
            tally["无信息"],
            flush=True,
        )
    assert results["s960"]["matched"] == 1783 and results["s1280"]["matched"] == 1866
    dump(ROOT / "scales/scores.json", results, True)


if __name__ == "__main__":
    build()
