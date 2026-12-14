"""Check the actual frame/annotation joins before fitting any model."""

from collections import Counter
import numpy as np
from common import *


def main():
    g = gold()
    explicit = g["src"] != "bulk"
    assert int(explicit.sum()) == 2204 and set(g["src"]) == {"accept", "edit", "bulk"}
    tally = {}
    total = Counter()
    fingerprints = {str(REF.relative_to(PROJECT)): sha(REF)}
    support = {}
    for i, c in enumerate(CLASSES):
        use = explicit & (g["label"] == i)
        support[c] = dict(
            count=int(use.sum()),
            episodes=len(set(g["v"][use])),
            folds_without_training=[
                v for v in VERS if v in g["v"][use] and not np.isin(g["v"][use], split(v)[0]).any()
            ],
        )
    for v in VERS:
        x, y, b = av_labels(v)
        n = len(y)
        path = DATA / "annotations/topics/edit" / f"v{v}_分段.json"
        segs = read(path)["segs"]
        assert all(s["ok"] and s["e"] > s["s"] for s in segs)
        assert all(s["e"] == t["s"] for s, t in zip(segs, segs[1:]))
        assert segs[0]["s"] == 0 and segs[-1]["e"] == n
        assert np.array_equal([s["s"] for s in segs[1:]], np.flatnonzero(b))
        assert np.array_equal(
            np.repeat([TOPICS.index(s["cat"]) for s in segs], [s["e"] - s["s"] for s in segs]), y
        )
        assert np.isfinite(x).all() and x.shape == (n, 693)
        img = DATA / "feat" / f"v{v}" / "img_clip.npy"
        vision = np.load(img, mmap_mode="r")
        assert vision.shape == (n, 768) and np.isfinite(vision).all()
        for f in [img, path, PREP / f"v{v}.npz", *sorted(RAW.glob(f"{v}_*.jsonl"))]:
            fingerprints[str(f.relative_to(PROJECT))] = sha(f)
        hits = np.flatnonzero(b)
        row = dict(
            seconds=n,
            chapters=len(segs),
            boundaries=len(hits),
            on_tens=int((hits % 10 == 0).sum()),
            same=int((y[hits] == y[hits - 1]).sum()),
            waiting=int((y == TOPICS.index("待机倒计时")).sum()),
            reviewed=int(((g["v"] == v) & explicit).sum()),
            reviewed_frames=len(set(g["t"][(g["v"] == v) & explicit])),
            subtitle_seconds=0,
            word_seconds=0,
            nonempty_blocks=0,
        )
        for f in frames(v):
            blocks = [s for s in f["blocks"] if s["text"].strip()]
            row["nonempty_blocks"] += len(blocks)
            row["word_seconds"] += int(len(blocks) > 0)
            for blk in blocks:
                cx, cy = np.asarray(blk["quad_px"]).mean(0) / [f["width"], f["height"]]
                if 0.80 <= cy <= 0.97 and abs(cx - 0.5) <= 0.22 and blk["rec_confidence"] >= 0.7:
                    row["subtitle_seconds"] += 1
                    break
        tally[v] = row
        total.update(row)
    for f in (PROJECT / "models/openocr_mobile").iterdir():
        if f.is_file():
            fingerprints[str(f.relative_to(PROJECT))] = sha(f)
    assert total["seconds"] == 34315 and total["same"] == 327 and total["boundaries"] == 488
    out = dict(
        total=dict(total),
        by_episode=tally,
        classes=support,
        fixed=int((g["fixed"] != "").sum()),
        sources=dict(Counter(g["src"].tolist())),
        sha256=fingerprints,
    )
    dump(ROOT / "survey.json", out, True)
    print(out["total"], out["sources"], out["fixed"])


if __name__ == "__main__":
    main()
