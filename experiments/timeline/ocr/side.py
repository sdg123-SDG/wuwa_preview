"""Position-aware surrounding character strings, repeated phrases, and local visual contrast."""

from common import *
from lexicon import norm, keywords
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import cv2

cv2.setNumThreads(1)


def texture(img, b):
    lw, lh = img.shape[1], img.shape[0]
    coords = b * np.array([lw, lh, lw, lh])
    x1, y1, x2, y2 = coords
    h = y2 - y1

    def get(k):
        a, b = int(max(0, x1 - k * h)), int(max(0, y1 - k * h))
        c, d = int(min(lw, x2 + k * h)), int(min(lh, y2 + k * h))
        sample = img[b : max(b + 1, d), a : max(a + 1, c)]
        if sample.size == 0:
            sample = np.zeros((1, 1, 3), "uint8")
        z = cv2.resize(sample, (36, 16), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(z, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(z, cv2.COLOR_BGR2HSV)
        edge = cv2.Sobel(gray, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(gray, cv2.CV_32F, 0, 1) ** 2
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 3], [0, 180, 0, 256]).ravel() / 576
        grayhist = np.histogram(gray, 8, (0, 256))[0] / 576
        colors = z.reshape(-1, 3).astype("f4")
        light = colors[gray.ravel() > gray.mean()]
        mean = colors.mean(0)
        fg = light.mean(0) if len(light) else mean
        return np.concatenate(
            [
                mean,
                colors.std(0),
                fg,
                fg - mean,
                [
                    np.sqrt(edge).mean(),
                    (edge > 17000.0).mean(),
                    hsv[:, :, 1].mean(),
                    gray.std(),
                    (gray > 215).mean(),
                ],
                hist,
                grayhist,
            ]
        )

    return np.concatenate((get(0.0), get(0.9)))


def documents(mode, v, ids, photo=True):
    z = np.load(ROOT / "features" / mode / f"{v}.npz")
    words = read(ROOT / "features" / mode / f"{v}.json")
    w = [norm(s) for s in words]
    boxes = z["B"]
    sub = z["sub"]
    t = z["t"]
    n = len(z["scr"])
    x = z["local"]
    docs = [[] for _ in range(n)]
    talk = [[] for _ in range(n)]
    for i, text in enumerate(w):
        if x[i, 10] > 0.5 and text:
            if sub[i]:
                talk[t[i]].append(text)
            else:
                docs[t[i]].append(i)
    ordered = np.argsort(t[ids])
    out = [None] * len(ids)
    numeric = [None] * len(ids)
    visual = [None] * len(ids)
    previous = -1
    for u in ordered:
        i = ids[u]
        s = t[i]
        word = w[i]
        if s != previous:
            left = list(range(max(0, s - 16), s))
            right = list(range(s + 1, min(n, s + 17)))
            before = " ".join(dict.fromkeys(a for j in left for a in talk[j]))
            after = " ".join(dict.fromkeys(a for j in right for a in talk[j]))
            distant = " ".join(
                dict.fromkeys(
                    w[k] for j in (left[::3] + right[::3]) for k in docs[j] if len(w[k]) > 1
                )
            )
            if photo:
                img = cv2.imread(str(DATA / f"frames/{v}/t_{s:06d}.jpg"))
            previous = s
        ranking = []
        for j in docs[s]:
            if j == i:
                continue
            dx, dy = x[j, 4:6] - x[i, 4:6]
            d = (dx**2 + (dy * 0.95) ** 2) ** 0.5
            ranking.append((d, j, dy, dx))
        ranking.sort()
        peer = " ".join(w[j] for _, j, dy, dx in ranking)
        near = " ".join(w[j] for d, j, dy, dx in ranking[:4] if d < 0.36)
        above = " ".join(w[j] for d, j, dy, dx in ranking[:6] if d < 0.27 and dy <= 0.008)
        below = " ".join(w[j] for d, j, dy, dx in ranking[:6] if d < 0.27 and dy > 0.008)
        name1 = " ".join(norm(a) for a in words[i].split())
        out[u] = (peer, near, above, below, before, after, distant, name1)
        units = {word[k : k + 2] for k in range(len(word) - 1)} or {word}
        nums = []
        for doc in (before, after, peer, distant):
            nums.extend(
                (
                    len(word) > 1 and word in doc,
                    sum(k in doc for k in units) / len(units),
                    sum(k in doc for k in word) / max(1, len(word)),
                    np.log1p(len(doc)),
                )
            )
        if ranking:
            j = ranking[0][1]
            nums.extend(
                [
                    x[j, 6] / max(x[i, 6], 0.01),
                    x[j, 7] / max(x[i, 7], 0.01),
                    abs(x[j, 0] - x[i, 0]),
                    abs(x[j, 2] - x[i, 2]),
                ]
            )
        else:
            nums.extend([0.0] * 4)
        numeric[u] = nums
        if photo:
            visual[u] = texture(img, boxes[i])
    return out, np.asarray(numeric, "f4"), np.asarray(visual, "f4") if photo else None


def match_ids(mode, v):
    from screen import map_targets

    g = gold()
    z = np.load(ROOT / "features" / mode / f"{v}.npz")
    B = z["B"]
    t = z["t"]
    out = {}
    for s in np.unique(g["t"][g["v"] == v]):
        r = np.flatnonzero((g["v"] == v) & (g["t"] == s))
        j = np.flatnonzero(t == s)
        out.update({i: j[k] for i, k in map_targets(g, r, B[j]).items()})
    return out


def extract(job):
    m, v = job
    root = ROOT / "side" / m
    if (root / (v + ".npz")).exists():
        return "cached"
    mapping = match_ids(m, v)
    data, numeric, visual = documents(m, v, np.array(list(mapping.values())))
    dump(root / (v + ".json"), data)
    save(root / (v + ".npz"), ix=list(mapping), numeric=numeric, visual=visual)
    return v, len(data)


def extras(mode, d):
    a = []
    docs = []
    photo = []
    nums = []
    for v in VERS:
        root = ROOT / "side" / mode
        x = np.load(root / f"{v}.npz")
        a.extend(x["ix"])
        docs.extend(read(root / f"{v}.json"))
        photo.append(x["visual"])
        nums.append(x["numeric"])
    assert (np.asarray(a) == d["ix"]).all()
    return np.asarray(docs, dtype=object), np.concatenate(nums), np.concatenate(photo)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        for r in pool.map(extract, [(m, v) for m in sys.argv[1:] for v in VERS]):
            print(r, flush=True)
