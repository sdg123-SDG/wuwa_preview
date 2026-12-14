"""Place CJK cells by estimated local pitch. Anchor rows are detected by grammar only."""

from lines import *
import base64


def anchors(v, gaps=False):
    d = read(cache / (v + "_lines.json"))
    pitch = d["pitch"]
    out = []
    freq = Counter(row["text"] for row in d["rows"] if row)
    for row in d["rows"]:
        if not row or row["pad"] > 7:
            continue
        w = row["text"]
        t = row["t"]
        if gaps:
            x, y, r, u = row["box"]
            chars = (r - x - 5.8) / pitch
            if (
                row["pad"] > 5
                or row["p"] < 0.84
                or abs(chars - len(w) - 1) > 0.35
                or not 5 <= len(w) <= 28
                or freq[w] < 2
            ):
                continue
            if len(w) != cjk(w) and not (
                len(w) == cjk(w) + 2 and re.search("[「『][一-龥]+[」』]", w)
            ):
                continue
        elif not (
            re.search(
                "属性的[四五]星共鸣者|[四五]星.{1,13}(?:同步上线|上架商城)|[四五]星共鸣者.{1,11}(?:活动|联动)唤取|^.{1,7}是[一]?[名位]$",
                w,
            )
        ):
            continue
        if re.search("[a-zA-Z0-9]", w):
            continue
        x, y, r, u = row["box"]
        n = round((r - x - 5.8) / pitch)
        if n < 2 or abs((r - x - 5.8) / pitch - n) > 0.38 or abs(n - len(w)) > 5:
            continue
        im = cv.imread(str(imgpath(v, t)))
        top = round((y + u) / 2 - 0.53 * pitch)
        bot = top + round(1.09 * pitch)
        gray = im[top:bot].min(2).astype("float32")
        rows = []
        for j in range(n):
            mid = 640 + pitch * (j - (n - 1) / 2)
            left = round(mid - pitch * 0.5)
            right = round(mid + pitch * 0.5)
            a = gray[:, left:right].copy()
            strong = max(160, np.percentile(a, 95))
            # Adaptive white top-hat and absolute luma for light and dark backgrounds.
            hi = cv.morphologyEx(
                a, cv.MORPH_OPEN, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
            )
            z = np.clip((a - strong + 44) * 5.7, 0, 255)
            b = np.minimum(
                np.clip((a - hi - 2) * 8, 0, 255), np.clip((a - strong + 78) * 3.4, 0, 255)
            )
            bitmaps = [np.uint8(k) for k in (z, b)]
            rows.append(
                dict(
                    shape=list(a.shape),
                    bytes=base64.b64encode(np.stack(bitmaps).tobytes()).decode(),
                )
            )
        out.append(dict(t=t, original=w, key=v + "/" + str(t), cells=rows))
    return out


if __name__ == "__main__":
    out = [line for k in versions for line in anchors(k, "--gaps" in sys.argv)]
    print(serial(out))
