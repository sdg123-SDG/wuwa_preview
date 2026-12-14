"""Numeric shape similarity, in-memory only. Return top Unicode results, not images."""

import os, json, sys, hashlib, base64
from pathlib import Path
from PIL import ImageFont
import numpy as np, cv2 as cv

cv.setNumThreads(1)
raw = Path(sys.argv[1]).read_bytes()
lines = json.loads(raw)
vocab = [chr(k) for k in range(0x4E00, 0x9FA6)] + list("「」『』·")


def vec(im):
    y, x = np.where(im >= 115)
    if len(y) < 5:
        return np.zeros(400, "f")
    im = im[y.min() : y.max() + 1, x.min() : x.max() + 1]
    a = cv.GaussianBlur(
        cv.resize(im, (20, 20), interpolation=cv.INTER_AREA).astype("f"), (3, 3), 0.64
    ).ravel()
    a -= a.mean()
    return a / max(1.0, np.linalg.norm(a))


query = []
for row in lines:
    for cell in row["cells"]:
        bitmaps = np.frombuffer(base64.b64decode(cell["bytes"]), np.uint8).reshape(
            -1, *cell["shape"]
        )
        query.append([vec(im) for im in bitmaps])
X = np.stack(query)
smax = np.full((len(query), len(vocab)), -1, "f")
avg = np.zeros_like(smax)
report = {}
for name in ["msyhbd.ttc", "msyh.ttc", "Dengb.ttf", "simhei.ttf"]:
    path = Path(os.environ["WINDIR"]) / "Fonts" / name
    if not path.exists():
        continue
    f = ImageFont.truetype(str(path), 29)

    def feature(w):
        mask = f.getmask(w, mode="L")
        w, h = mask.size
        return vec(np.array(mask, dtype=np.uint8).reshape(h, w))

    Z = np.stack([feature(c) for c in vocab])
    sim = np.maximum(X[:, 0] @ Z.T, X[:, 1] @ Z.T)
    np.maximum(sim, smax, out=smax)
    avg += sim
    report[name] = round(float(sim.max(1).mean()), 6)
    print(name, report[name], flush=True)
score = 0.69 * smax + 0.31 * avg / len(report)
results = {}
n = 0
for row in lines:
    out = []
    for _ in row["cells"]:
        s = score[n]
        n += 1
        ii = np.argpartition(-s, 3)[:3]
        out.append([[vocab[i], round(float(s[i]), 5)] for i in ii[np.argsort(-s[ii])]])
    results[row["key"]] = dict(text=row["original"], matches=out)
payload = {"source": hashlib.sha256(raw).hexdigest(), "scores": results, "fonts": report}
Path(sys.argv[-1]).write_text(json.dumps(payload), encoding="utf8")
print(len(lines), len(query), len(vocab))
