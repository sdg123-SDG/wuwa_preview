"""One subtitle line per timestamp. Merge adjacent geometry before temporal voting."""

from shared import *


def baseline(B):
    mid = Counter()
    widths = []
    for bs in B:
        for b in bs:
            x, y, r, u = b["box"]
            n = len(b["w"])
            if (
                b["layout"] == "字幕候选"
                and n >= 8
                and b["p"] > 0.95
                and cjk(b["w"]) == n
                and 22 <= (r - x) / n <= 34
                and u - y >= 24
            ):
                mid[round((y + u) / 8) * 4] += 1
                widths.append((r - x - 6) / n)
    if not widths:
        return 666, 28.0
    return mid.most_common(1)[0][0], float(np.median(widths))


def raw_line(t, bs, yy, pitch):
    pieces = []
    for b in bs:
        x, y, r, u = b["box"]
        w = b["w"]
        h = u - y
        if b["p"] < 0.55 or not w or r < 186 or x > 1094:
            continue
        if abs((y + u) / 2 - yy) > max(15, pitch * 0.64) or not (pitch * 0.66 < h < pitch * 1.85):
            continue
        if b["layout"] != "字幕候选" and not (
            h > 0.95 * pitch and 0.55 * pitch < (r - x) / max(1, len(w)) < 1.6 * pitch
        ):
            continue
        if re.search(
            "版权所有|仅供|最终效果|实际为准|KURO|仅作|供参考|中的画面|游戏内实际", w, re.I
        ):
            continue
        pieces.append(b)
    if not pieces:
        return
    pieces.sort(key=lambda b: -b["p"] * 0.5 - (b["box"][2] - b["box"][0]) / 1280)
    keep = []
    for b in pieces:
        x, y, r, u = b["box"]
        if any(
            min(r, l["box"][2]) - max(x, l["box"][0]) > 0.42 * min(r - x, l["box"][2] - l["box"][0])
            for l in keep
        ):
            continue
        keep.append(b)
    pieces = sorted(keep, key=lambda b: b["box"][0])
    rows = []
    for z in pieces:
        if (
            rows
            and z["box"][0] - rows[-1][-1]["box"][2] < pitch * 1.95
            and abs(sum(z["box"][1::2]) - sum(rows[-1][-1]["box"][1::2])) < pitch * 0.66
        ):
            rows[-1].append(z)
        else:
            rows.append([z])

    def merit(z):
        x = z[0]["box"][0]
        r = z[-1]["box"][2]
        return (r - x) - 3 * abs((x + r) / 2 - 640) + 60 * max(b["p"] for b in z)

    row = max(rows, key=merit)
    x = row[0]["box"][0]
    r = row[-1]["box"][2]
    y = round(mean([b["box"][1] for b in row]))
    u = round(mean([b["box"][3] for b in row]))
    w = "".join(b["w"] for b in row)
    off = abs((x + r) / 2 - 640)
    if off > pitch * 2.2 or cjk(w) == 0:
        return
    keys = [[t, b["index"]] for b in row]
    p = sum(b["p"] * len(b["w"]) for b in row) / len(w)
    return dict(t=t, keys=keys, text=w, p=shorten(p), box=[x, y, r, u], pad=shorten(off))


def readlines(B):
    y, pitch = baseline(B)
    return [raw_line(t, bs, y, pitch) for t, bs in enumerate(B)], pitch


def gather(v):
    Q, B, M, d = source(v)
    sub, p = readlines(B)
    save(cache / (v + "_lines.json"), dict(rows=sub, pitch=p))
    return (
        v,
        round(p, 2),
        sum(bool(r) for r in sub),
        sum(bool(r and len(r["keys"]) > 1) for r in sub),
    )


if __name__ == "__main__":
    print(parallel(gather, n=5))
