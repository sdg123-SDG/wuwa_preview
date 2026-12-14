from reread import *


def boxes(im):
    color = cv.inRange(im, (162, 162, 162), (255, 255, 255))
    col = (color > 0).sum(0)
    es = np.flatnonzero(np.diff(np.r_[False, col > 0, False])).reshape(-1, 2)
    height = len(color)
    slots = []
    for a, b in es:
        left = int(a)
        right = int(b)
        if slots and right - slots[-1][0] < height * 0.80 and a - slots[-1][1] <= height * 0.16:
            slots[-1][1] = right
        else:
            slots.append([left, right])
    rect = []
    for a, b in slots:
        ys = np.where((color[:, a:b] > 0).sum(1))[0]
        top = int(min(ys))
        bot = int(max(ys)) + 1
        if b - a < height * 0.40 or bot - top < height * 0.46:
            continue
        rect.append((a, top, b, bot))
    return rect


def variants(im, box):
    l, t, r, b = box
    g = im[t:b, l:r].copy()
    for size in [4, 8, 2]:
        gray = cv.cvtColor(g, cv.COLOR_BGR2GRAY)
        aa = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX)
        for p in [
            g,
            cv.cvtColor(aa, cv.COLOR_GRAY2BGR),
            cv.cvtColor(
                np.clip((gray.astype("f") - 112) * 2.2, 0, 255).astype("uint8"), cv.COLOR_GRAY2BGR
            ),
        ]:
            x = cv.copyMakeBorder(p, size, size, size, size, cv.BORDER_CONSTANT, value=(0, 0, 0))
            for canvas in (x, 255 - x):
                yield canvas
                yield np.tile(canvas, (1, 3, 1))


def run(v):
    Q, B, M, d = source(v)
    output = {}
    for tag, r in read(cache / (v + "_reread.json")).items():
        if (
            r["kind"] != "pv"
            or "PV" in r["word"].upper()
            or not re.search(r"[「」【】,『』]", r["word"])
        ):
            continue
        b = next(x for x in B[r["t"]] if x["index"] == r["block"])
        z = crop(cv.imread(str(imgpath(v, r["t"]))), b, 0, 0)
        boxes0 = boxes(z)
        if len(boxes0) != cjk(r["word"]):
            continue
        votes = []
        for box in boxes0:
            weighted = Counter()
            for w, p in batch(list(variants(z, box))):
                cs = re.findall("[一-龥]", w)
                if not cs or p < 0.35:
                    continue
                k, n = Counter(cs).most_common(1)[0]
                if n > len(cs) / 2:
                    weighted[k] += p**2
            votes.append({k: round(z, 4) for k, z in weighted.most_common(5)})
        output[tag] = dict(word=r["word"], votes=votes, boxes=boxes0)
    save(cache / (v + "_glyph.json"), output)
    return v, len(output)


if __name__ == "__main__":
    print(parallel(run, n=5))
