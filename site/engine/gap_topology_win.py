"""Strong prior for the number of closed counters on a printed character."""

import hashlib, json, base64, os, sys
from PIL import ImageFont
from pathlib import Path
from functools import lru_cache
import cv2 as cv, numpy as np

cv.setNumThreads(1)
raw = Path(sys.argv[1]).read_bytes()
allrows = json.loads(raw)
votes = json.loads(Path(sys.argv[2]).read_bytes())
assert votes["source"] == hashlib.sha256(raw).hexdigest()


def counters(im, threshold):
    mask = np.uint8(im > threshold)
    i, j = np.where(mask)
    if not len(i):
        return (0, 0)
    mask = np.pad(mask[min(i) : max(i) + 1, min(j) : max(j) + 1], 1)
    count, labels, stats, centers = cv.connectedComponentsWithStats(1 - mask, connectivity=4)
    H, W = mask.shape
    valid = [
        x / W < 0.46
        for (a, b, c, d, n), (x, y) in zip(stats[1:], centers[1:])
        if a > 0 and b > 0 and a + c < W and b + d < H and n >= max(3, 0.005 * H * W)
    ]
    return sum(valid), len(valid) - sum(valid)


fonts = [
    ImageFont.truetype(str(Path(os.environ["WINDIR"]) / "Fonts" / f), 46)
    for f in ["msyhbd.ttc", "msyh.ttc", "Dengb.ttf", "simhei.ttf"]
    if (Path(os.environ["WINDIR"]) / "Fonts" / f).exists()
]
from collections import Counter


@lru_cache(None)
def topology(ch):
    seq = []
    for f in fonts:
        m = f.getmask(ch, mode="L")
        w, h = m.size
        seq.append(counters(np.asarray(m, "uint8").reshape(h, w), 120))
    return Counter(seq).most_common(1)[0]


scores = {}
for line in allrows:
    result = {}
    for j, (cell, top) in enumerate(zip(line["cells"], votes["scores"][line["key"]]["matches"])):
        if top[1][1] < 0.7 or top[0][1] - top[1][1] > 0.13:
            continue
        im = np.frombuffer(base64.b64decode(cell["bytes"]), np.uint8).reshape(-1, *cell["shape"])[0]
        obs, n = Counter(counters(im, t) for t in [80, 115, 136, 157, 180]).most_common(1)[0]
        if n < 4 or sum(obs) == 0:
            continue
        penalty = [
            0.116 if obs != p and num >= 3 else 0.0 for p, num in [topology(w) for w, s in top]
        ]
        if not min(penalty) < max(penalty):
            continue
        result[j] = dict(counters=list(map(int, obs)), penalty=penalty)
    if result:
        scores[line["key"]] = result
payload = {"source": votes["source"], "scores": scores}
Path(sys.argv[-1]).write_text(json.dumps(payload), encoding="utf8")
print(len(scores), sum(len(s) for s in scores.values()))
