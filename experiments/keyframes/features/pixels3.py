"""Visual descriptors from supplied raw video frames only."""

from base3 import *
from concurrent.futures import ProcessPoolExecutor
import cv2, time

cv2.setNumThreads(1)


def ph(v):
    return np.load(ROOT / "hash" / (v + ".npz"))["value"]


def resize(im, w=96, h=54):
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def props(y, s, d):
    hd = np.bincount((y.ravel() // 16), minlength=16).astype("f") / y.size
    return [
        y.mean(),
        y.std(),
        np.mean(y < 18),
        np.mean(y > 230),
        -(hd * np.log2(hd + 1e-9)).sum(),
        s.mean(),
        s.std(),
        np.mean(s > 130),
        d.mean(),
        d.std(),
        np.mean(d > 120),
        np.mean(d > 24),
    ]


def pic(v, t):
    p = DATA / f"frames/{v}/t_{t:06d}.jpg"
    im = cv2.imread(str(p), cv2.IMREAD_REDUCED_COLOR_2)
    assert im is not None, p
    im = resize(im, 256, 144)
    b, g, r = cv2.split(im.astype("f"))
    y = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    u, s, _ = cv2.split(hsv)
    dx = cv2.Sobel(y, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(y, cv2.CV_32F, 0, 1)
    # Exact integer squares in float32, followed by deterministic square root. Avoid approximate SIMD magnitude near 120.
    d = np.sqrt(dx * dx + dy * dy)
    lap = cv2.Laplacian(y, cv2.CV_32F)
    c1 = r - g
    c2 = (r + g) * 0.5 - b
    feats = props(y, s, d)
    regs = [
        (y[18:122, 50:206], s[18:122, 50:206], d[18:122, 50:206]),
        (y[120:], s[120:], d[120:]),
        (y[:31], s[:31], d[:31]),
    ]
    for yc, sc, dc in regs:
        part = props(yc, sc, dc)
        feats.extend(part[i] for i in [0, 1, 4, 5, 8, 10])
    feats.extend(
        [
            np.mean(np.abs(lap)),
            lap.std(),
            np.mean(abs(lap) > 50),
            d.mean() / (np.mean(np.abs(lap)) + 1e-4),
            (abs(dx).mean() - abs(dy).mean()) / (d.mean() + 1e-4),
            cv2.absdiff(y, y[:, ::-1]).mean(),
            cv2.absdiff(y[:, :128], y[:, 128:]).mean(),
            b.mean(),
            r.mean(),
            g.mean(),
            c1.mean(),
            c1.std(),
            c2.mean(),
            c2.std(),
            np.hypot(c1.std(), c2.std()) + 0.3 * np.hypot(c1.mean(), c2.mean()),
            y[:10].mean(),
            y[-10:].mean(),
            d[:, :50].mean(),
            d[:, 206:].mean(),
            np.mean((s < 50) & (y > 180)),
            np.mean((s < 50) & (y < 90)),
            (np.std(y[:10], axis=1) < 6).mean(),
            (np.std(y[-10:], axis=1) < 6).mean(),
        ]
    )

    def hist(x, k=16, maxn=256):
        return cv2.calcHist([x], [0], None, [k], [0, maxn]).reshape(-1) / x.size

    h = np.concatenate(
        [
            hist(y),
            hist(u, 12, 180),
            hist(s, 8),
            hist(y[16:122, 50:206]),
            hist(u[16:122, 50:206], 12, 180),
        ]
    )
    return resize(im), h, np.asarray(feats, "f"), resize(np.minimum(d, 255).astype("uint8"), 24, 14)


def pxpath(v):
    return ROOT / "pixels" / (v + ".npz")


def process(job):
    v, b, e = job
    return v, b, e, [np.stack(d) for d in zip(*(pic(v, i) for i in range(b, e)))]


def run():
    st = time.monotonic()
    jobs = []
    for v in VERS:
        if pxpath(v).is_file():
            continue
        n = dur(v)
        jobs.extend((v, b, min(n, b + 240)) for b in range(0, n, 240))
    agg = []
    with ProcessPoolExecutor(14) as pool:
        for v, b, e, x in pool.map(process, jobs):
            agg.append(x)
            if e == dur(v):
                a, y, z, d = [np.concatenate(xs) for xs in zip(*agg)]
                agg = []
                assert len(a) == e and np.isfinite(z).all()
                save(pxpath(v), image=a, hist=y, stat=z, edge=d)
                print(v, e, z.shape, round(time.monotonic() - st, 2), flush=True)


if __name__ == "__main__":
    run()
