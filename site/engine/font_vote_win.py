"""Optional system-font cross-check, use input and output JSON paths on Windows, never copy font files.
The input is generated from OpenOCR regions and the recognition vocabulary.
The output consists of numerical template matches (no images or font files)."""

import sys, os, json
import cv2 as cv, numpy as np
from PIL import ImageFont
from pathlib import Path

cv.setNumThreads(1)
raw = Path(sys.argv[1]).read_bytes()
import hashlib

job = json.loads(raw)
vocab = job["vocab"]


def vec(im):
    ys, xs = np.where(im >= 110)
    if len(ys) < 5:
        return np.zeros(400, np.float32)
    im = im[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    signal = cv.resize(im, (20, 20), interpolation=cv.INTER_AREA)
    a = cv.GaussianBlur(signal.astype("f"), (3, 3), 0.63).ravel()
    a -= a.mean()
    return a / max(1.0, np.linalg.norm(a))


X = np.stack([vec(np.array(r["bitmap"], dtype="uint8")) for r in job["rows"]])
S = []
fonts = []
report = {}
for name in ["msyh.ttc", "msyhbd.ttc", "simhei.ttf", "Deng.ttf", "Dengb.ttf", "simsun.ttc"]:
    path = Path(os.environ["WINDIR"]) / "Fonts" / name
    if not path.exists():
        continue
    fonts.append(name)
    f = ImageFont.truetype(str(path), 29)

    def feature(w):
        mask = f.getmask(w, mode="L")
        w, h = mask.size
        return vec(np.array(mask, dtype=np.uint8).reshape(h, w))

    Z = np.stack([feature(c) for c in vocab])
    sim = X @ Z.T
    S.append(sim)
    report[name] = float(np.mean(np.max(sim, axis=1)))
A = np.stack(S)
score = np.amax(A, axis=0) * 0.69 + np.mean(A, axis=0) * 0.31
out = {}
for meta, row in zip(job["rows"], score):
    IDs = np.argsort(-row, kind="stable")[:5]
    out[meta["key"]] = [(vocab[i], round(float(row[i]), 5)) for i in IDs]
payload = {"source": hashlib.sha256(raw).hexdigest(), "scores": out, "fonts": report}
Path(sys.argv[-1]).write_text(json.dumps(payload), encoding="utf8")
print(len(out), len(vocab), report)
