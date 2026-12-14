"""Episode-local OpenOCR agreement. Pixel reads and their position alone, no entity list or edited text."""

from common import ROOT, VERS, read, dump
from lexicon import norm
from collections import Counter, defaultdict
from rapidfuzz.distance import Levenshtein, LCSseq
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import re
import sys

RE_CJK = re.compile(r"[一-鿿]{3,14}")
QUOTED = re.compile(r"[「『《“【]([一-鿿·]{3,18})[」』》”】]")


def propose(q, i, context):
    # Only replace a CJK word if text elsewhere in the scene provides independent evidence.
    words, seconds, boxes, conf, sub, full, mentions, quoted, counter = context
    s = words[i]
    n = len(s)
    t = seconds[i]
    if not RE_CJK.fullmatch(q["text"]) or sub[i] or conf[i] > 0.932:
        return None
    pool = defaultdict(dict)
    anchor = defaultdict(set)
    for j in range(
        int(np.searchsorted(seconds, t - 11)), int(np.searchsorted(seconds, t + 11, side="right"))
    ):
        if j == i or conf[j] < max(0.83, conf[i] + 0.024):
            continue
        u = words[j]
        if len(u) < n - 1 or len(u) > 42:
            continue
        if len(set(u) & set(s)) < 2:
            continue
        if not sub[j] and max(abs(boxes[j] - boxes[i])) < 0.045 and conf[j] < 0.93:
            continue
        choices = set(quoted[j])
        if len(u) <= n + 1:
            choices.add(u)
        if n >= 4 and len(u) > n:
            for k in range(len(u) - n + 1):
                choices.add(u[k : k + n])
        for a in choices:
            if not RE_CJK.fullmatch(a) or abs(n - len(a)) > 1:
                continue
            sim = Levenshtein.normalized_similarity(a, s)
            if sim < 0.66:
                if (
                    len(a) < 4
                    or sim < 0.50
                    or a not in quoted[j]
                    or full[a] < 3
                    or LCSseq.similarity(s, a) < 2
                ):
                    continue
            if len(a) != n and not (a in quoted[j] or full[a] >= 3):
                continue
            if len(a) != n and (a in s or s in a):
                continue
            if sub[j]:
                anchor[a].add("caption")
            if a in quoted[j]:
                anchor[a].add("title")
            if full[a] >= 3:
                anchor[a].add("word")
            if len(u) > n and any(a in b for b in quoted[j]):
                anchor[a].add("quote")
            pool[a][int(seconds[j])] = max(pool[a].get(int(seconds[j]), 0.0), float(conf[j]))
    options = []
    for a, item in pool.items():
        if a == s or len(item) < 2 or not anchor[a]:
            continue
        if full[s] > max(3, full[a]) and counter[s] >= counter[a] and "title" not in anchor[a]:
            continue
        mean = np.mean(list(item.values()))
        if mean < conf[i] + 0.04:
            continue
        sim = Levenshtein.normalized_similarity(a, s)
        merit = sim + 0.045 * min(5, len(item)) + 0.08 * len(anchor[a]) + 0.13 * mean
        options.append((merit, a, mean, len(item), sorted(anchor[a])))
    if not options:
        return None
    options.sort(reverse=True)
    if len(options) > 1 and options[0][0] - options[1][0] < 0.055:
        return None
    _, a, mean, nv, reason = options[0]
    return a, float(mean), nv, reason


def process(job):
    source, mode, v = job
    folder = ROOT / "reads" / mode
    file = folder / (v + ".json")
    if file.exists():
        return mode, v, "cached"
    seq = read(ROOT / "reads" / source / f"{v}.json")
    data = ROOT / "features" / source
    z = np.load(data / f"{v}.npz")
    words = [norm(w) for w in read(data / f"{v}.json")]
    blocks = [b for f in seq for b in f["blocks"]]
    assert [norm(b["text"]) for b in blocks] == words
    seconds = z["t"]
    boxes = z["B"]
    conf = z["local"][:, 10]
    sub = z["sub"]
    full = Counter(w for w, c in zip(words, conf) if c > 0.88)
    quoted = [[norm(p) for p in QUOTED.findall(b["text"])] for b in blocks]
    mentions = Counter(s for a in quoted for s in a)
    context = words, seconds, boxes, conf, sub, full, mentions, quoted, Counter(words)
    audit = []
    for i, b in enumerate(blocks):
        new = propose(b, i, context)
        if new is None:
            continue
        text, score, nv, reason = new
        if mode.endswith("guarded"):
            if conf[i] > 0.85 or "caption" not in reason or not set(reason) & {"title", "quote"}:
                continue
        audit.append(
            dict(
                i=i,
                t=int(seconds[i]),
                from_ocr=b["text"],
                to_ocr=text,
                confidence=float(conf[i]),
                support=nv,
                evidence=reason,
            )
        )
        b["prior_read"] = b["text"]
        b["text"] = text
        b["rec_confidence"] = score
    dump(folder / (v + ".changes.json"), audit)
    dump(file, seq)
    return mode, v, len(audit)


if __name__ == "__main__":
    source, mode = sys.argv[1:3]
    assert source != mode
    with ProcessPoolExecutor(max_workers=9) as pool:
        for z in pool.map(process, [(source, mode, v) for v in VERS]):
            print(z, flush=True)
    # References are used only by this evaluation stage, after predictions are stored.
    from reading import audit

    audit(mode)
