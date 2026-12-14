"""Recheck small print on stable gift slides. No table of codes or of reward quantities."""

from reread import *


def strokes(im, box):
    x, y, r, u = box
    a = cv.cvtColor(im[y:u, x:r], cv.COLOR_BGR2GRAY)
    H, W = a.shape
    out = []
    for th in (0, 10, -10):
        k = cv.threshold(a, 0, 255, cv.THRESH_OTSU + cv.THRESH_BINARY)[0]
        g = cv.threshold(a, k + th, 255, cv.THRESH_BINARY)[1]
        if g.mean() > 127:
            g = 255 - g
        _, _, stats, _ = cv.connectedComponentsWithStats(g)
        centers = sorted(
            a + c / 2
            for a, _, c, h, z in stats[1:].tolist()
            if h >= 0.4 * H and 0.695 * W < a < W - 0.68 * H and c <= 0.25 * H and h >= 2.1 * c
        )
        cluster = []
        for c in reversed(centers):
            if not cluster or 0.145 * H < cluster[-1] - c < 0.36 * H:
                cluster.append(c)
            else:
                break
        out.append(len(cluster))
    return int(np.median(out))


def detect(v):
    Q, B, M, d = source(v)
    hits = {}
    for q in Q:
        if q["topic"] != "兑换码":
            continue
        group = defaultdict(list)
        for t in range(q["start"], q["end"]):
            if not any("有效期" in b["w"] for b in B[t]):
                continue
            for b in B[t]:
                w = b["w"]
                if b["k"] != "奖励" or b["layout"] != "版面文字" or b["p"] < 0.77:
                    continue
                m = re.fullmatch(r"([一-龥]{2,12}?)([川I1l|]{1,4})?([*x×])?(\d{1,6})?", w)
                if not m:
                    continue
                if (m[2] and m[3]) or not m[4]:
                    group[m[1]].append((t, b, m[4]))
        for label, items in group.items():
            if len(items) < 4:
                continue
            selected = np.linspace(1, len(items) - 2, min(7, len(items) - 2)).astype(int)
            candidates = []
            for i in selected:
                t, b, amount = items[i]
                im = cv.imread(str(imgpath(v, t)))
                if amount:
                    n = strokes(im, b["box"])
                    candidates.append(
                        [t, b["index"], label + "I" * n + "×" + amount if n in (2, 3) else "", n]
                    )
                else:
                    pool = Counter()
                    for pad in [1.15, 1.75, 2.5]:
                        x, y, r, u = b["box"]
                        ext = dict(box=(x, y, min(im.shape[1], int(r + pad * (u - y))), u))
                        variants = list(expansions(im, ext, False))
                        for w, p in batch(variants):
                            s = clean(w)
                            m = re.fullmatch(r"(.+?)[*×xX](\d{1,6})", s)
                            if m and p > 0.78 and sim(m[1], label) > 0.76:
                                pool[m[2]] += float(p) ** 2
                    total = sum(pool.values())
                    best = pool.most_common(1)
                    found = (
                        label + "×" + best[0][0]
                        if best and best[0][1] > 1.1 and best[0][1] > 0.78 * total
                        else ""
                    )
                    candidates.append([t, b["index"], found, dict(pool)])
            hits[str(q["id"]) + "/" + label] = candidates
    save(cache / (v + "_gifts.json"), hits)
    return (v, {k: dict(Counter(r[2] for r in rows)) for k, rows in hits.items()})


if __name__ == "__main__":
    print(parallel(detect, n=5))
