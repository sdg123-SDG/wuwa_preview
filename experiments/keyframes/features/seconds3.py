"""Label-free features for ALL original seconds. No chapter intervals used."""

from base3 import *
from pixels3 import pxpath, ph
from metrics3 import ham
from lexicon import norm
from scipy.ndimage import uniform_filter1d, maximum_filter1d, minimum_filter1d
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from concurrent.futures import ProcessPoolExecutor
import time


def stack(*arr):
    return np.column_stack(arr).astype("f4")


def mean(x, r):
    return uniform_filter1d(x, size=2 * r + 1, axis=0, mode="nearest")


def mx(x, r):
    return maximum_filter1d(x, size=2 * r + 1, axis=0, mode="nearest")


def mi(x, r):
    return minimum_filter1d(x, size=2 * r + 1, axis=0, mode="nearest")


def shift(x, dt):
    return x[(np.arange(len(x)) + dt).clip(0, len(x) - 1)]


def l1(x, dt):
    return np.abs(x - shift(x, dt)).mean(axis=1)


def flat2(x):
    return x.reshape(len(x), -1)


def cum(x):
    return np.vstack([np.zeros((1, x.shape[1])), x.cumsum(0, dtype=np.float64)])


def runlens(good):  # link[t] says frame t looks like its predecessor
    t = np.arange(len(good))
    b = np.maximum.accumulate(np.where(good, 0, t))
    e = np.minimum.accumulate(np.where(good, len(t), t)[::-1])[::-1]
    e = np.r_[e[1:], len(t)] - 1
    return stack(t - b, e - t, np.minimum(t - b, e - t), e - b, (t - b + 0.5) / (e - b + 1))


def features_motion(z, v):
    y = z["stat"]
    g = z["image"].astype("f")
    n = len(g)
    tt = np.arange(n)
    # Downsample before differences, isolating content from bottom subtitles.
    small = g.reshape(n, 18, 3, 32, 3, 3).mean((2, 4))
    pix = flat2(small[:, 1:15, 1:-1])
    ed = flat2(z["edge"].astype("f")[:, 1:12])
    hist = np.sqrt(z["hist"].astype("f"))
    H = ham(ph(v))
    hh = H[tt, np.maximum(0, tt - 1)].astype("f")
    mae = l1(pix, -1)
    all_d = []
    for d in (1, 2, 4, 8):
        for dt in (-d, d):
            all_d.extend([H[tt, (tt + dt).clip(0, n - 1)], l1(pix, dt), l1(hist, dt), l1(ed, dt)])
    pair = stack(hh, mae, l1(hist, -1), l1(ed, -1))
    basic = [
        np.minimum(pair, shift(pair, 1)),
        np.maximum(pair, shift(pair, 1)),
        shift(pair, 1) - pair,
        runlens(hh < 12),
        runlens(hh < 20),
        runlens(mae < 15),
        runlens(mae < 35),
    ]
    for r in (2, 6):
        basic.extend([mean(pair, r), mi(pair, r), mx(pair, r)])
    acc = []
    for d in (2, 5, 12, 30):
        b = (tt[:, None] + np.arange(-d, d + 1)).clip(0, n - 1)
        A = H[tt[:, None], b].astype("f")
        acc.extend([A.mean(1), A.std(1), (A < 12).mean(1), (A < 18).mean(1)])
    far = np.abs(tt[:, None] - tt[None, :]) > 40
    for k in (6, 12, 18):
        near = H < k
        acc.extend([np.log1p(near.sum(1)), np.log1p((near & far).sum(1))])
    acc.extend([np.where(far, H, 65).min(1), H.mean(1), H.std(1)])
    loc = stack(y[:, [0, 1, 4, 5, 8, 10, 13, 16, 31, 44]], mae, hh)
    local = [loc - mean(loc, 4), loc - mean(loc, 14), loc - mx(loc, 3)]
    return stack(*all_d, *basic, *acc), stack(*local), small


def hvec(strings):
    return HashingVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        binary=True,
        norm="l2",
        alternate_sign=False,
        n_features=1 << 17,
        dtype=np.float32,
        lowercase=False,
    ).transform(strings)


def smoothed(x, r):
    from scipy import sparse

    n = x.shape[0]
    m = sparse.diags([1.0] * (2 * r + 1), np.arange(-r, r + 1), shape=(n, n), dtype="f4")
    return normalize(m @ x, copy=False)


def dot(x, y):
    return x.multiply(y).sum(axis=1).A1


def text_vectors(v):
    a, b = read(UP / f"timeline/isolated/{v}.json")
    return hvec(a), hvec(b)


def textmotion(v):
    sub, scr = text_vectors(v)
    acc = [dot(scr, sub)]
    for r in (2, 8, 22):
        x = smoothed(scr, r)
        w = smoothed(sub, r)
        acc.extend([dot(scr, x), dot(sub, w), dot(scr, w), dot(x, w)])
    for dt in (-8, -3, -1, 1, 3, 8):
        j = (np.arange(scr.shape[0]) + dt).clip(0, scr.shape[0] - 1)
        acc.extend([dot(scr, scr[j]), dot(sub, sub[j])])
    return stack(*acc)


def ocr(v):
    file = UP / f"features/isolated/{v}.npz"
    with np.load(file) as z:
        t = z["t"]
        sub = z["sub"]
        f = z["local"]
        scr = z["scr"]
        talk = z["talk"]
    w = read(file.with_suffix(".json"))
    n = len(scr)
    words = [norm(s) for s in w]
    ctr = Counter(s for s in words if s)
    freq = np.array([ctr[s] for s in words])
    length = np.array([len(s) for s in words])
    han = np.array([sum("一" <= c <= "鿿" for c in s) for s in words])
    num = np.array([sum(c.isdigit() for c in s) for s in words])
    x, y, b, h, a, conf, det = f[:, 4], f[:, 5], f[:, 6], f[:, 7], f[:, 8], f[:, 10], f[:, 11]
    good = (~sub) & (conf > 0.45) & (length > 0)
    sure = good & (conf > 0.82)
    eligible = good & (han >= 2) & (freq < n * 0.18)

    def total(mask, value):
        return np.bincount(t[mask], weights=np.broadcast_to(value, t.shape)[mask], minlength=n)

    def high(mask, value):
        q = np.zeros(n)
        np.maximum.at(q, t[mask], value[mask])
        return q

    def low(mask, value):
        q = np.ones(n)
        np.minimum.at(q, t[mask], value[mask])
        return q

    # screen totals, separate subtitle and recurring overlays
    xy = [
        total(q, 1)
        for q in (
            (~sub),
            good,
            sure,
            eligible,
            sub,
            good & (conf > 0.96),
            good & (freq > n * 0.18),
            good & (freq <= 3),
            good & ((freq >= 4) & (freq < n * 0.18)),
        )
    ]
    xy.extend(
        [
            total(good, a),
            total(good, han),
            total(good, length),
            total(good, num),
            total(good, conf),
            total(good, det),
            total(sure, a),
            total(sure, han),
            total(eligible, a),
            total(eligible, han),
            total(sub, a),
            total(sub, han),
            total(sub, length),
        ]
    )
    xy.extend([high(good, u) for u in (h, b, a, conf, det, han, length, num)])
    xy.extend([high(eligible, u) for u in (h, b, a, conf, han)])
    xy.extend(
        [
            low(good, y),
            high(good, y),
            low(good, x),
            high(good, x),
            total(good, h) / np.maximum(1, xy[1]),
            xy[13] / np.maximum(1, xy[1]),
        ]
    )
    xy.extend(
        [
            total(good & mask, 1)
            for mask in (
                x < 0.33,
                x > 0.67,
                y < 0.25,
                y > 0.75,
                (y > 0.25) & (y < 0.75),
                (x > 0.28) & (x < 0.72) & (y < 0.84),
                h > 0.056,
                (h > 0.034) & (conf > 0.8),
                a > 0.012,
                (han >= 3) & (han <= 10),
            )
        ]
    )
    xy.extend(
        [
            scr.sum(1),
            talk.sum(1),
            (scr > 0).sum(1),
            (talk > 0).sum(1),
            np.minimum(scr, mean(talk, 15)).sum(1),
        ]
    )
    base = stack(*xy)
    pick = base[:, [1, 3, 4, 9, 10, 16, 20, 21, 23, 25, 30, 50]]
    context = stack(
        mean(pick, 4),
        pick - mean(pick, 5),
        pick - mx(pick, 5),
        pick - shift(pick, -1),
        pick - shift(pick, 1),
        textmotion(v),
    )
    return base, context, stack(scr, talk)


def audio(v):
    with np.load(PREP / f"v{v}.npz") as z:
        x = z["x"][:, 540:591].astype("f")
    part = stack(
        x[:, 48:], x[:, :24].mean(1), x[:, 24:48].mean(1), x[:, :6].mean(1), x[:, 15:24].mean(1)
    )
    return stack(part, mean(part, 3), part - mean(part, 10), l1(x, -1), l1(x, 1), x[:, :24])


def process(v):
    st = time.monotonic()
    with np.load(pxpath(v)) as z:
        visual = z["stat"]
        mv, local, small = features_motion(z, v)
    txt, ctx, cues = ocr(v)
    parts = dict(
        visual=visual,
        motion=mv,
        quality=local,
        ocr=txt,
        transcript=ctx,
        cues=cues,
        sound=audio(v),
        tiny=small.astype("u1"),
    )
    for a in parts.values():
        assert len(a) == dur(v) and np.isfinite(a).all()
    save(ROOT / "seconds" / (v + ".npz"), **parts)
    return v, round(time.monotonic() - st, 2)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        print(list(pool.map(process, VERS)))
    print({k: a.shape for k, a in np.load(ROOT / "seconds/3.0.npz").items()})
