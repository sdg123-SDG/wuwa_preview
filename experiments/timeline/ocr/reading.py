"""Label-free geometric aggregation, repeated-read consensus and diagnostics for OpenOCR."""

from common import *
from screen import geometry, union_frames, nonempty, overlap, map_targets
from lexicon import norm
import re
from collections import Counter
from rapidfuzz.distance import Levenshtein
from concurrent.futures import ProcessPoolExecutor

HEADER = re.compile(
    r"(?:属性|类型|种类|类别|武器种类|素材|时间|开始时间|截止时间|活动时间|活动日期|有效期至|数量|声优|配音|名称|兑换码|奖励内容|适用范围|日期|条件)$"
)
SUFFIX = re.compile(r"^(?:UP|[X×*]\s*[0-9]{1,7})[!！]*$", re.I)


def merged(f, margin=0.0):
    b = nonempty(f)
    geom = geometry(b, f) * [1280, 720, 1280, 720]
    if not b:
        return dict(f, blocks=[])
    center = (geom[:, :2] + geom[:, 2:]) * 0.5
    h = np.maximum(5, geom[:, 3] - geom[:, 1])
    used = set()
    options = []
    for i, z in enumerate(b):
        text = z["text"].strip()
        word = norm(text)
        hdr = bool(HEADER.search(word) or text.endswith((":", "：")))
        if not hdr and not word:
            continue
        gap = geom[:, 0] - geom[i, 2]
        for j in np.flatnonzero(
            (gap >= -0.23 * h[i])
            & (gap <= 1.06 * h[i])
            & (abs(center[:, 1] - center[i, 1]) < 0.4 * h[i])
            & (h / h[i] > 0.52)
            & (h / h[i] < 1.65)
        ):
            s = b[j]["text"].strip()
            if j == i or len(norm(s)) > 16:
                continue
            if (hdr and not HEADER.search(norm(s)) and len(norm(s)) > 0) or (
                re.search("[一-鿿]", word) and SUFFIX.fullmatch(s)
            ):
                options.append((abs(gap[j]) + abs(center[j, 1] - center[i, 1]), i, int(j)))
    changes = {}
    for _, i, j in sorted(options):
        if i in used or j in used:
            continue
        used.update([i, j])
        a, b2 = b[i], b[j]
        changes[i] = dict(
            text=a["text"] + b2["text"],
            det_confidence=(a["det_confidence"] + b2["det_confidence"]) / 2,
            rec_confidence=(a["rec_confidence"] + b2["rec_confidence"]) / 2,
            merged=2,
        )
        geom[i, :2] = np.minimum(geom[i, :2], geom[j, :2])
        geom[i, 2:] = np.maximum(geom[i, 2:], geom[j, 2:])
    out = []
    for i, orig in enumerate(b):
        if i in used and i not in changes:
            continue
        z = changes.get(i, dict(orig))
        # Include a margin of one eighth of the detected line height on each side when enabled.
        if margin or i in changes:
            x0, y0, x1, y1 = geom[i]
            d = min((y1 - y0), (x1 - x0) * 1.5) * margin
            a, b0 = max(0, round(x0 - d)), max(0, round(y0 - d))
            c, d2 = min(1279, round(x1 + d)), min(719, round(y1 + d))
            z["quad_px"] = [[a, b0], [c, b0], [c, d2], [a, d2]]
        out.append(z)
    return dict(f, blocks=out)


def consensus(sequence):
    sources = [[dict(b) for b in f["blocks"]] for f in sequence]
    bounds = [geometry(f["blocks"], f) for f in sequence]
    for t, (f, coords) in enumerate(zip(sequence, bounds)):
        indexes = [
            i
            for i, z in enumerate(f["blocks"])
            if z["rec_confidence"] < 0.93 and len(norm(z["text"])) >= 2
        ]
        if not indexes:
            continue
        votes = [Counter() for i in indexes]
        scores = [{} for i in indexes]
        for s in range(max(0, t - 4), min(len(sequence), t + 5)):
            if not len(bounds[s]):
                continue
            iou, _ = overlap(coords[indexes], bounds[s])
            for k, j in enumerate(iou.argmax(1)):
                if iou[k, j] < 0.60:
                    continue
                base = sources[t][indexes[k]]["text"]
                z = sources[s][j]
                c = z["rec_confidence"]
                text = z["text"]
                if (
                    c < 0.5
                    or not norm(text)
                    or Levenshtein.normalized_similarity(norm(base), norm(text)) < 0.50
                ):
                    continue
                votes[k][text] += c**3 * iou[k, j]
                scores[k][text] = max(c, scores[k].get(text, 0.0))
        for k, i in enumerate(indexes):
            if not votes[k]:
                continue
            z = f["blocks"][i]
            best, w = votes[k].most_common(1)[0]
            c = scores[k][best]
            if (
                w >= 1.40
                and w > sum(votes[k].values()) * 0.51
                and c > z["rec_confidence"] + 0.02
                and best != z["text"]
            ):
                f["blocks"][i] = dict(z, text=best, initial=z["text"], rec_confidence=c)
    return sequence


def get(v, tag):
    if tag in ("openwide", "openclean", "openmix", "litewide"):
        style = "litewide" if tag == "litewide" else "openwide"
        raw = (f for p in sorted((ROOT / "redetect" / style / v).glob("*.json")) for f in read(p))
        if tag == "openmix":
            seq = [merged(union_frames(f, g)) for f, g in zip(raw, frames(v), strict=True)]
        else:
            seq = [merged(f) for f in raw]
        if tag in ("openclean", "openmix"):
            consensus(seq)
        return seq
    raw = (f for p in sorted((ROOT / "native" / v).glob("*.json")) for f in read(p))
    seq = []
    for a, b in zip(frames(v), raw, strict=True):
        if tag.startswith("l960"):
            f = a
        elif tag.startswith("lnative"):
            f = union_frames(b, a)
        elif tag.startswith("ldual"):
            f = union_frames(a, b)
        else:
            raise KeyError(tag)
        seq.append(merged(f, 0.125 if "rim" in tag else 0.0))
    if tag.endswith("track"):
        consensus(seq)
    return seq


def make(pair):
    tag, v = pair
    folder = ROOT / "reads" / tag
    path = folder / (v + ".json")
    if path.exists():
        return tag, v, "cached"
    seq = get(v, tag)
    assert len(seq) == read(PREP / f"v{v}.json")["seconds"]
    dump(path, seq)
    return (
        tag,
        v,
        sum(1 for f in seq for b in f["blocks"] if "merged" in b),
        sum(1 for f in seq for b in f["blocks"] if "initial" in b),
    )


def audit(tag):
    g = gold()
    exp = g["src"] != "bulk"
    h = np.zeros(len(exp), bool)
    correct = []
    events = 0
    total = 0
    for v in VERS:
        seq = read(ROOT / "reads" / tag / (v + ".json"))
        for t in np.unique(g["t"][g["v"] == v]):
            f = seq[t]
            assert (f["episode"], f["second"]) == (v, t)
            refs = np.flatnonzero((g["v"] == v) & (g["t"] == t))
            b = f["blocks"]
            m = map_targets(g, refs, geometry(b, f))
            if exp[refs].any():
                events += len(b)
            total += len(b)
            for i in refs:
                if i in m:
                    h[i] = True
                if g["fixed"][i]:
                    s = b[m[i]]["text"] if i in m else ""
                    correct.append(
                        dict(
                            v=v,
                            t=int(t),
                            target=str(g["fixed"][i]),
                            prediction=s,
                            exact=norm(s) == norm(g["fixed"][i]),
                        )
                    )
    by = {c: int(np.sum(exp & h & (g["label"] == j))) for j, c in enumerate(CLASSES)}
    result = dict(
        matched=int((exp & h).sum()),
        labeled=int(h.sum()),
        per_class=by,
        candidates=events,
        words=total,
        corrected_cases=correct,
        exact=sum(q["exact"] for q in correct),
    )
    dump(ROOT / "reads" / tag / "audit.json", result, True)
    print(
        tag,
        result["matched"],
        by["无信息"],
        by["角色"],
        by["版本名"],
        result["exact"],
        events,
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        list(pool.map(make, [(tag, v) for tag in sys.argv[1:] for v in VERS]))
    for tag in sys.argv[1:]:
        audit(tag)
