"""Second pass. Persistent OCR, intra-program recurring screens, image composition and plateaux."""

from features3 import *
from seconds3 import mx, mi, runlens, hvec, smoothed, dot
from lexicon import norm
from scipy.special import softmax
from scipy.ndimage import uniform_filter1d
from collections import Counter
import cv2

cv2.setNumThreads(1)


def weighted(x, w):
    return (x * w).sum(1) / np.maximum(1e-5, w.sum(1))


def frame_recurrence(v):
    z = load_sec(v)
    rgb = z["tiny"].astype("f4") / 255
    n = len(rgb)
    t = np.arange(n)
    l = rgb[:, 1:16]
    # Low-resolution layouts, edge, brightness-independent structure
    with np.load(pxpath(v)) as q:
        edge = q["edge"][:, 1:12].reshape(n, -1).astype("f4") / 255
        hist = np.sqrt(q["hist"].astype("f4"))
    y = l.mean(3).reshape(n, -1)
    SS = []
    for x in (normalize(y - y.mean(1, keepdims=True)), normalize(edge), normalize(hist)):
        sim = x @ x.T
        short = abs(t[:, None] - t[None, :])
        near = sim.copy()
        near[short > 15] = -2.0
        pre = sim[t, (t - 1).clip(0)]
        post = sim[t, (t + 1).clip(0, n - 1)]
        far = sim.copy()
        far[short < 45] = -2.0
        df = np.partition(far, (-6, -25, -100), axis=1)
        SS.extend(
            [
                pre,
                post,
                pre - post,
                np.minimum(pre, post),
                sim.mean(1),
                sim.std(1),
                far.max(1),
                df[:, -6],
                df[:, -25],
                df[:, -100],
                (near > 0.94).sum(1),
                (near > 0.84).sum(1),
                (near > 0.72).sum(1),
                np.log1p((far > 0.94).sum(1)),
                np.log1p((far > 0.84).sum(1)),
                np.log1p((far > 0.72).sum(1)),
            ]
        )
        del sim, short, near, far, df
    return stack(*SS)


def composition(v):
    with np.load(pxpath(v)) as q:
        x = q["image"].astype("f4") / 255
    n, H, W, _ = x.shape
    y = x.mean(3)
    v = x.max(3)
    sat = v - x.min(3)
    dx = np.abs(np.diff(y, axis=2, prepend=y[:, :, :1]))
    dy = np.abs(np.diff(y, axis=1, prepend=y[:, :1]))
    yy, xx = np.mgrid[:H, :W]
    yy = (yy + 0.5) / H
    xx = (xx + 0.5) / W
    center = (xx > 0.24) & (xx < 0.76) & (yy > 0.18) & (yy < 0.83)
    center2 = (xx > 0.38) & (xx < 0.62) & (yy > 0.25) & (yy < 0.68)
    third = (
        np.minimum(abs(xx - 1 / 3), abs(xx - 2 / 3))
        + 0.75 * np.minimum(abs(yy - 1 / 3), abs(yy - 2 / 3))
        < 0.15
    )
    a = []
    for u in (
        dx + dy,
        sat,
        v,
        np.abs(y - y.mean((1, 2), keepdims=True)),
        np.abs(np.diff(y, axis=0, prepend=y[:1])),
    ):
        amp = u.mean((1, 2))
        cy = (u * yy).mean((1, 2)) / (amp + 1e-5)
        cx = (u * xx).mean((1, 2)) / (amp + 1e-5)
        a.extend([amp, cy, cx, np.abs(cx - 0.5), np.abs(cy - 0.5), u.std((1, 2))])
        for mask in (center, center2, third, yy < 0.24, yy > 0.82, xx < 0.25, xx > 0.75):
            score = u[:, mask].mean(1)
            a.extend([score, score / (amp + 1e-5)])
    ed = dx + dy
    for u in (ed, dx, dy):
        a.extend([u.mean(1).std(1), u.mean(2).std(1), u.mean(2).max(1), u.mean(1).max(1)])
    face = (
        (x[:, :, :, 2] > x[:, :, :, 1])
        & (x[:, :, :, 1] > x[:, :, :, 0])
        & (sat > 0.04)
        & (sat < 0.4)
        & (v > 0.5)
    )
    a.extend([face.mean((1, 2)), face[:, center].mean(1), face[:, center2].mean(1)])
    return stack(*a)


def content(v):
    f = UP / f"features/isolated/{v}.npz"
    with np.load(f) as z:
        t = z["t"]
        l = z["local"]
        sub = z["sub"]
        lex = z["lex"]
    n = dur(v)
    words = np.array([norm(w) for w in read(f.with_suffix(".json"))])
    lengths = np.array(list(map(len, words)))
    zh = np.array([sum("一" <= c <= "鿿" for c in s) for s in words])
    digits = np.array([sum(c.isdigit() for c in s) for s in words])
    x, y, w, b, a, sc = l[:, 4], l[:, 5], l[:, 6], l[:, 7], l[:, 8], l[:, 10]
    keep = (~sub) & (lengths >= 2) & (sc > 0.55)
    rows = defaultdict(list)
    for j in np.flatnonzero(keep):
        rows[words[j]].append(j)
    counts = np.zeros_like(x)
    persistent = np.zeros_like(x)
    peak = np.zeros_like(x)
    front = np.zeros_like(x)
    end = np.zeros_like(x)
    for word, jj in rows.items():
        ts = t[jj]
        counts[jj] = len(ts)
        k = np.r_[True, np.diff(ts) > 2]
        first = np.maximum.accumulate(np.where(k, ts, 0))
        last = np.minimum.accumulate(np.where(np.r_[k[1:], True], ts, n)[::-1])[::-1]
        front[jj] = ts - first
        end[jj] = last - ts
        persistent[jj] = last - first + 1
        peak[jj] = np.searchsorted(ts, ts + 6) - np.searchsorted(ts, ts - 5)
    noise = (lex[:, 10] > 0) | (counts > n * 0.12)
    ok = keep & (~noise) & (sc > 0.7) & ((zh >= 2) | (digits > 1))
    long = ok & (persistent >= 3)
    header = ok & (b > 0.033) & (y < 0.78) & (zh >= 2)
    recent = ok & (front < 2) & (end >= 2)

    def total(mask, value=1):
        return np.bincount(t[mask], weights=np.broadcast_to(value, t.shape)[mask], minlength=n)

    def high(mask, value):
        out = np.zeros(n)
        np.maximum.at(out, t[mask], value[mask])
        return out

    def maxi(mask):
        return [
            total(mask),
            total(mask, zh),
            total(mask, a),
            high(mask, a),
            high(mask, b),
            high(mask, sc),
            high(mask, lengths),
        ]

    A = []
    for m in (
        ok,
        long,
        header,
        recent,
        ok & (y < 0.33),
        ok & (digits > 0),
        keep & noise,
        keep & ~ok,
    ):
        A += maxi(m)
    for vv in [
        persistent,
        peak,
        front,
        end,
        np.minimum(front, end),
        np.log1p(counts),
        persistent / (counts + 0.1),
        sc,
        np.log1p(lengths),
    ]:
        A.extend(
            [
                high(ok, vv),
                total(ok, vv) / np.maximum(1, total(ok)),
                total(ok, vv * a) / np.maximum(1.0e-5, total(ok, a)),
            ]
        )
    A.extend([total(ok, lex[:, i]) for i in range(17)])
    docs = [[] for _ in range(n)]
    for j in np.flatnonzero(ok):
        docs[t[j]].append(words[j])
    informative = hvec([" ".join(x) for x in docs])
    sub, _ = text_vectors(v)
    for radius in [1, 4, 12, 30]:
        y = smoothed(informative, radius)
        ss = smoothed(sub, radius)
        A.extend([dot(y, informative), dot(ss, informative), dot(y, ss)])
    for offset in [-3, -1, 1, 3]:
        i = (np.arange(n) + offset).clip(0, n - 1)
        A.extend([dot(informative, informative[i]), dot(informative, sub[i])])
    v0 = stack(*A)
    key = v0[
        :,
        [
            0,
            1,
            2,
            3,
            7,
            9,
            14,
            15,
            16,
            21,
            28,
            35,
            42,
            49,
            56,
            60,
            63,
            65,
            68,
            72,
            100,
            101,
            104,
            107,
        ],
    ]
    return (
        v0,
        stack(key - mean(key, 5), key - mx(key, 6), key - shift(key, -1), key - shift(key, 1)),
        informative,
        sub,
    )


def prep_sec(v):
    track, local, info, sub = content(v)
    recur = frame_recurrence(v)
    comp = composition(v)
    data = dict(track=track, local=local, recur=recur, comp=comp)
    check(data, dur(v))
    save(ROOT / f"signals/{v}.npz", **data)
    return data, info, sub


def d_between(x, y):
    return stack(
        (x - y).mean(1), np.abs(x - y).mean(1), np.std(x - y, axis=1), np.linalg.norm(x - y, axis=1)
    )


def rel_card(v, q, data, info, sub):
    cols = defaultdict(list)
    hashes = ph(v)
    recur = data["recur"]
    tr = data["track"]
    comp = data["comp"]
    # Restrict to interpretable recurrence, salience and track indicators.
    ff = stack(
        recur[:, [0, 1, 4, 6, 8, 10, 11, 13, 14, 16, 17, 20, 22, 24, 26, 28, 30]],
        tr[
            :,
            [
                0,
                1,
                2,
                3,
                7,
                9,
                14,
                15,
                16,
                21,
                28,
                35,
                42,
                49,
                56,
                60,
                63,
                65,
                68,
                72,
                100,
                101,
                104,
                107,
            ],
        ],
        comp[:, [0, 3, 5, 7, 9, 11, 20, 27, 40, 47, 65, 67, 80, 87, 100, 112]],
    )
    for r in q:
        t = np.array(r["t"])
        s = r["start"]
        e = r["end"]
        n = len(t)
        j = np.arange(n)
        delta = np.abs(t[:, None] - t[None, :])
        H = ham(hashes[t])
        acc = []
        D = (info[t] @ info[s:e].T).toarray()
        W = (info[t] @ sub[s:e].T).toarray()
        C = (info[t] @ info[t].T).toarray()
        for a in (D, W):
            acc.extend(
                [
                    neighbor(a),
                    np.sqrt((a * a).mean(1)),
                    (a > 0.15).sum(1),
                    (a > 0.4).sum(1),
                    (a > 0.85).sum(1),
                ]
            )
        for A in (C > 0.55, H < 14, ((C > 0.20) & (H < 25)) | (H < 10)):
            np.fill_diagonal(A, True)
            c = A.sum(1)
            lo = np.where(A, t[None, :], e).min(1)
            hi = np.where(A, t[None, :], s).max(1)
            cnt = np.tril(A, k=-1).sum(1)
            mid = abs((cnt + 0.5) / c - 0.5)
            acc.extend([c, lo - s, e - hi, t - lo, hi - t, cnt, mid, hi - lo, c / n, cnt / c])
            key = ff[t][:, [0, 1, 6, 11, 17, 19, 21, 23, 29, 31, 35, 41, 43, 45, 49]]
            near = np.where(A[:, :, None], key[None, :, :], -np.inf).max(1)
            acc.extend([key - near, key - (A.astype("f4") @ key) / c[:, None]])
        cols["group"].append(stack(*acc))
        cols["context"].append(matrix_stats(ff[t]))
    return catparts(cols)


def worker(job):
    v, modes, again = job
    ts = time.monotonic()
    target = ROOT / f"signals/{v}.npz"
    if not target.exists() or again:
        data, info, sub = prep_sec(v)
    else:
        data = dict(np.load(target))
        _, _, info, sub = content(v)
    for mode in modes:
        q = layout(v, mode)
        t = flat(q)
        out = {k: a[t] for k, a in data.items()}
        out.update(rel_card(v, q, data, info, sub))
        check(out, len(t))
        save(ROOT / "extra" / mode / (v + ".npz"), t=t, **out)
    return v, {k: v.shape[1] for k, v in out.items()}, round(time.monotonic() - ts, 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="*", default=["ref", "auto"])
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    with ProcessPoolExecutor(9) as pool:
        for r in pool.map(worker, [(v, args.modes, args.force) for v in VERS]):
            print(r, flush=True)
