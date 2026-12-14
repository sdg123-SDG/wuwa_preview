from shared import *


def make():
    dic = PROJ / "models" / "openocr_mobile" / "ppocr_keys_v1.txt"
    alphabet = [w for w in dic.read_text().splitlines() if cjk(w) == len(w) == 1]
    out = []
    for v in versions:
        Q, B, M, d = source(v)
        for tag, r in read(cache / (v + "_glyph.json")).items():
            t, i = map(int, tag.split("/"))
            bb = next(b["box"] for b in B[t] if b["index"] == i)
            x, y, l, u = bb
            im = cv.imread(str(imgpath(v, t)))[y:u, x:l]
            z = im.min(axis=2).astype("f")
            for n, (a, b, c, d) in enumerate(r["boxes"]):
                pixels = z[b:d, a:c]
                pixels = np.clip((pixels - 105) * 2.0, 0, 255).astype("uint8")
                out.append(dict(key=f"{v}/{tag}/{n}", bitmap=pixels.tolist()))
    return dict(vocab=alphabet, rows=out)


if __name__ == "__main__":
    print(serial(make()))
