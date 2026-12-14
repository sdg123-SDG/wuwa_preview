"""Repeat the existing mobile recognizer on the video itself, without a dictionary of names."""

from shared import *
from itertools import product
import onnxruntime as ort

MODELS = PROJ / "models/openocr_mobile"


@lru_cache(None)
def model():
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    net = ort.InferenceSession(
        str(MODELS / "openocr_rec_model.onnx"), opts, providers=["CPUExecutionProvider"]
    )
    return net, [""] + (MODELS / "ppocr_keys_v1.txt").read_text().splitlines() + [" "]


def batch(imgs):
    net, dic = model()
    inp = net.get_inputs()[0]
    out = []
    step = 1 if isinstance(inp.shape[0], int) else 12
    for i in range(0, len(imgs), step):
        part = imgs[i : i + step]
        widths = [max(2, round(img.shape[1] * 48 / img.shape[0])) for img in part]
        W = inp.shape[-1] if isinstance(inp.shape[-1], int) else max(320, max(widths))
        X = np.zeros((len(part), 3, 48, W), "f")
        for k, im in enumerate(part):
            n = min(W, widths[k])
            X[k, :, :, :n] = (
                cv.resize(im, (n, 48), interpolation=cv.INTER_CUBIC)[:, :, ::-1]
                .transpose(2, 0, 1)
                .astype("f")
                / 127.5
                - 1
            )
        pred = net.run(None, {inp.name: X})[0]
        if abs(pred[0, 0].sum() - 1) > 0.01:
            pred = np.exp(pred - pred.max(-1, keepdims=True))
            pred /= pred.sum(-1, keepdims=True)
        for p in pred:
            arr = p.argmax(1)
            zone = (arr != 0) & np.r_[True, arr[1:] != arr[:-1]]
            z = np.flatnonzero(zone)
            out.append(
                (
                    "".join(dic[j] for j in arr[zone]),
                    float(p[z, arr[zone]].mean()) if z.size else 0.0,
                )
            )
    return out


def crop(im, b, dy, dx=0.04):
    x, y, r, u = b["box"]
    h = u - y
    return im[
        max(0, round(y - h * dy)) : min(im.shape[0], round(u + h * dy)),
        max(0, round(x - h * dx)) : min(im.shape[1], round(r + h * dx)),
    ]


def expansions(im, b, rich=True):
    for dy in (-0.06, 0.025, 0.1, 0.2) if rich else (0, 0.10):
        cut = crop(im, b, dy)
        if min(cut.shape[:2]) < 4:
            continue
        a = cv.resize(cut, None, fx=2.5, fy=2.5, interpolation=cv.INTER_CUBIC)
        bright = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
        mask = cv.inRange(a, (155, 155, 155), (255, 255, 255))
        sharp = cv.addWeighted(a, 1.9, cv.GaussianBlur(a, (0, 0), 2.1), -0.9, 0)
        bw = cv.cvtColor(cv.GaussianBlur(mask, (3, 3), 0.7), cv.COLOR_GRAY2BGR)
        yield a
        yield sharp
        yield 255 - bw
        if rich:
            yield bw
            yield 255 - a
            yield cv.cvtColor(255 - cv.equalizeHist(bright), cv.COLOR_GRAY2BGR)
            for fx in [0.82, 1.18]:
                yield cv.resize(sharp, None, fx=fx, fy=1.0)
                yield cv.resize(255 - bw, None, fx=fx, fy=1.0)


def collect(v):
    Q, B, _, _ = source(v)
    relevant = {}
    for q in Q:
        if q["topic"] == "兑换码":
            rows = [
                (t, b)
                for t in range(q["start"], q["end"])
                for b in B[t]
                if b["k"] == "兑换码" and re.fullmatch("[A-Z0-9]{6,22}", b["w"])
            ]
            if rows:
                for t, b in rows[:: max(1, len(rows) // 5)][:6]:
                    relevant[t, b["index"]] = ("code", b)
    for t, bs in enumerate(B):
        for b in bs:
            if b["layout"] == "字幕候选" and "版本PV" in b["w"].upper() and b["p"] > 0.7:
                if re.search(r"版本PV\S{3,}", b["w"], re.I):
                    relevant[t, b["index"]] = ("pv", b)
                elif b["w"].upper().endswith("PV"):
                    for i in range(t + 1, min(t + 6, len(B))):
                        for x in B[i]:
                            if (
                                x["layout"] == "字幕候选"
                                and cjk(x["w"]) >= 3
                                and "PV" not in x["w"].upper()
                            ):
                                relevant[i, x["index"]] = ("pv", x)
    rows = {}
    for (t, j), (kind, b) in sorted(relevant.items()):
        im = cv.imread(str(imgpath(v, t)))
        variants = list(expansions(im, b, kind == "pv"))
        results = [(clean(w), shorten(p)) for w, p in batch(variants) if len(w) >= 2 and p > 0.55]
        rows[f"{t}/{j}"] = dict(
            kind=kind,
            t=t,
            block=j,
            word=b["w"],
            prior=b["p"],
            variants=results,
            hash=sha(imgpath(v, t)),
        )
    save(cache / (v + "_reread.json"), rows)
    return (v, len(rows))


if __name__ == "__main__":
    print(parallel(collect, n=5))
