"""Second look at isolated bright glyphs under a detected short section header.
OpenOCR alone supplies candidate text. All rectangles come from the pixels.
"""

from common import *
from screen import geometry, overlap
from lexicon import norm
from cues import cue
from run_openocr import make_reader, recognize
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import cv2, re
import argparse


def locate(image, r):
    x, y, u, z = r
    c = (x + u) / 2.0
    h = z - y
    if h < 11 or h > 68 or z > 675 or u - x < 1.8 * h:
        return []
    xmin = max(0, round(c - max(2.5 * h, (u - x) * 0.67)))
    xmax = min(1280, round(2 * c - xmin))
    ymin = max(0, round(z - 0.10 * h))
    ymax = min(720, round(z + 3.0 * h))
    if xmax <= xmin or ymax <= ymin:
        return []
    gray = cv2.cvtColor(image[ymin:ymax, xmin:xmax], cv2.COLOR_BGR2GRAY)
    bg, fg = np.percentile(gray, [50, 98])
    if bg > 128 or fg - bg < 42:
        return []
    cut = np.clip(bg + 0.5 * (fg - bg), 88, 192)
    mask = (gray > cut).astype("uint8")
    k = max(2, int(round(h * 0.14)))
    labels = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((k, k), "uint8")))[2][1:]
    options = []
    for left, top, w, ht, pixels in labels:
        if not (0.62 <= ht / h <= 1.98 and 0.46 <= w / ht <= 1.42 and pixels / (w * ht) > 0.20):
            continue
        cx, cy = xmin + left + w * 0.5, ymin + top + ht * 0.5
        if abs(cx - c) > max(0.73 * h, 0.19 * (u - x)) or cy < z + 0.28 * h or cy > z + 1.95 * h:
            continue
        if top + ht >= len(gray) or (top == 0 and ht < h):
            continue
        # A single glyph should not be an interior character of a longer line of text.
        if any(
            (b != left or t != top)
            and b > 1
            and b + ww < gray.shape[1] - 1
            and 0.62 * ht < hh < 1.5 * ht
            and abs(t + hh * 0.5 - top - ht * 0.5) < 0.39 * ht
            and abs(b + ww * 0.5 - left - w * 0.5) < 1.7 * ht
            for b, t, ww, hh, _ in labels
        ):
            continue
        cost = abs(cx - c) / h + abs(cy - z - 0.84 * h) / h + abs(np.log(w / ht)) * 0.25
        options.append((cost, cx, cy, max(w, ht)))
    return sorted(options)[:1]


def square(x, y, h, r):
    a, b = max(0, round(x - h * r)), max(0, round(y - h * r))
    c, d = min(1279, round(x + h * r)), min(719, round(y + h * r))
    return a, b, c, d


def tta(image, x, y, h, reader):
    _, rec, alphabet, _, _ = reader
    votes = Counter()
    peak = Counter()
    n = Counter()
    for radius in (0.59, 0.76):
        a, b, c, d = square(x, y, h, radius)
        crop = image[b:d, a:c]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(gray, [15, 98])
        enhanced = np.uint8(np.clip((gray - lo) * 255 / max(1.0, hi - lo), 0, 255))
        contrast = cv2.cvtColor(255 - enhanced, cv2.COLOR_GRAY2BGR)
        for v in [crop, contrast, np.tile(contrast, (1, 3, 1))]:
            word, conf = recognize(v, rec, alphabet)
            chars = re.findall(r"[一-鿿]", word)
            if not chars or conf < 0.32:
                continue
            char, count = Counter(chars).most_common(1)[0]
            if len(chars) > 1 and count <= len(chars) / 2:
                continue
            votes[char] += conf**1.4
            peak[char] = max(peak[char], conf)
            n[char] += 1
    if not votes:
        return None
    top, score = votes.most_common(1)[0]
    return top, float(peak[top]), int(n[top]), float(score / sum(votes.values()))


def proposals(job):
    source, v = job
    path = ROOT / "glyph_isolated" / source / (v + ".json")
    if path.exists():
        return v, "cached"
    reader = make_reader()
    out = []
    rows = read(ROOT / "reads" / source / f"{v}.json")
    for t, f in enumerate(rows):
        blocks = f["blocks"]
        headers = [
            (j, cue(norm(b["text"])))
            for j, b in enumerate(blocks)
            if 2 <= len(norm(b["text"])) <= 13 and b["rec_confidence"] >= 0.7
        ]
        headers = [p for p in headers if p[1]]
        if not headers:
            continue
        b = geometry(blocks, f) * [1280, 720, 1280, 720]
        center = (b[:, :2] + b[:, 2:]) / 2
        im = None
        for j, kind in headers:
            r = b[j]
            h = r[3] - r[1]
            others = [
                k
                for k in range(len(blocks))
                if k != j
                and abs(center[k, 0] - center[j, 0]) < 1.45 * h
                and r[3] + 0.1 * h < center[k, 1] < r[3] + 2.4 * h
                and len(norm(blocks[k]["text"])) > 1
            ]
            if others:
                continue
            if im is None:
                im = cv2.imread(str(PROJECT / f["frame"]))
            for _, cx, cy, d in locate(im, r):
                coord = square(cx, cy, d, 0.77)
                iou, inside = overlap(np.asarray([coord]), b)
                ids = [
                    k
                    for k in range(len(blocks))
                    if k != j and (iou[0, k] > 0.32 or inside[0, k] > 0.61)
                ]
                if len(ids) > 1 or any(len(norm(blocks[k]["text"])) > 1 for k in ids):
                    continue
                guess = tta(im, cx, cy, d, reader)
                if not guess:
                    continue
                out.append(
                    dict(
                        t=t,
                        header=j,
                        kind=kind,
                        rect=coord,
                        previous=ids[0] if ids else -1,
                        word=guess[0],
                        conf=guess[1],
                        count=guess[2],
                        vote=guess[3],
                    )
                )
    dump(path, out)
    return (
        v,
        len(out),
        sum(a["count"] >= 2 for a in out),
        Counter(a["kind"] for a in out).most_common(3),
    )


def fill(job):
    source, dest, v = job
    seq = read(ROOT / "reads" / source / f"{v}.json")
    candidates = read(ROOT / "glyph_isolated" / source / (v + ".json"))
    applied = 0
    for i, r in enumerate(candidates):
        a, b, c, d = r["rect"]
        # Accept two independent views, or verify a single confident reading by repeated temporal agreement.
        reps = [
            z
            for z in candidates[max(i - 12, 0) : i + 13]
            if abs(z["t"] - r["t"]) <= 6
            and z["word"] == r["word"]
            and z["kind"] == r["kind"]
            and max(abs(u - v) for u, v in zip(z["rect"], r["rect"])) < 10
        ]
        if not (
            (r["count"] >= 2 and r["vote"] > 0.45 and r["conf"] > 0.55)
            or (len(reps) >= 3 and r["conf"] > 0.50)
        ):
            continue
        z = dict(
            text=r["word"],
            rec_confidence=r["conf"],
            det_confidence=r["vote"],
            quad_px=[[a, b], [c, b], [c, d], [a, d]],
            glyph_link=r["kind"],
            parent=r["header"],
        )
        f = seq[r["t"]]
        p = r["previous"]
        if p >= 0:
            prior = f["blocks"][p]
            if prior["rec_confidence"] > z["rec_confidence"] + 0.1 and re.fullmatch(
                r"[一-鿿]", prior["text"]
            ):
                z["text"] = prior["text"]
                z["rec_confidence"] = prior["rec_confidence"]
            f["blocks"][p] = z
        else:
            f["blocks"].append(z)
        applied += 1
    dump(ROOT / "reads" / dest / f"{v}.json", seq)
    return v, applied


if __name__ == "__main__":
    source, dest = sys.argv[1:3]
    assert source != dest
    with ProcessPoolExecutor(max_workers=9) as pool:
        for a in pool.map(proposals, [(source, v) for v in VERS]):
            print(a, flush=True)
        for a in pool.map(fill, [(source, dest, v) for v in VERS]):
            print(a, flush=True)
    from reading import audit

    audit(dest)
