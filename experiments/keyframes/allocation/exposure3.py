"""Quantify the historical sampling process separately from selection.
No access to a manual start/end or selection when computing any automatic feature.
"""

from base3 import *
from kf_api import candidates, CUT_TH, MAX_CANDS
from concurrent.futures import ProcessPoolExecutor
import time, itertools

E = read(ROOT / "exposure_plan.json")
DIR = ROOT / "exposure"


def fast(a, b, hh):
    keep = []
    last = None
    for i in range(a, b):
        h = hh[i]
        if last == None or (h ^ last).bit_count() >= CUT_TH:
            last = h
            keep.append(i)
    if len(keep) > MAX_CANDS:
        step = (len(keep) - 1) / (MAX_CANDS - 1)
        keep = [keep[round(j * step)] for j in range(MAX_CANDS)]
    if len(keep) < 8 and b - a >= 16:
        for j in range(8):
            t = int(a + (j + 0.5) * (b - a) / 8)
            if all(abs(t - u) > 2 for u in keep):
                keep.append(t)
    return sorted(keep)


def side(p, n, snap):
    if p == 0 or p == n:
        return [p]
    if snap:
        t = 5 * ((p + 2) // 5)
        return sorted(set(max(0, min(n, t + 5 * i)) for i in range(-4, 5)))
    return sorted(
        set(max(0, min(n, p + i)) for i in [-20, -12, -8, -5, -3, -2, -1, 0, 1, 2, 3, 5, 8, 12, 20])
    )


def exposure(r, n, hh, snap):
    s = r["start"]
    e = r["end"]
    ts = r["t"]
    ids = {t: j for j, t in enumerate(ts)}
    lo = side(s, n, snap)
    hi = side(e, n, snap)
    options = [
        (a, b)
        for a, b in itertools.product(lo, hi)
        if b > a and b > s and a < e and b - a >= 0.45 * (e - s)
    ]
    if not options:
        options = [(s, e)]
    bounds = np.array(options)
    a, b = bounds.T
    p = np.abs(bounds - np.array([s, e]))
    x = p.sum(1)
    y = p.max(1)
    penalty = np.minimum(1.0, np.minimum((b - a) / (e - s), (e - s) / (b - a)) * 1.5)
    w = np.stack(
        [
            np.exp(-x / 6.0) * penalty,
            np.exp(-x / 3.0) * penalty,
            np.exp(-x / 12.0) * penalty,
            penalty,
            np.exp(-abs(a - s) / 3.0 - abs(b - e) / 9.0) * penalty,
            np.exp(-abs(a - s) / 9.0 - abs(b - e) / 3.0) * penalty,
        ]
    )
    w = w / w.sum(1, keepdims=True)
    M = np.zeros((len(options), len(ts)))
    J = np.zeros_like(M)
    Q = np.zeros_like(M)
    for i, (sa, eb) in enumerate(options):
        t = fast(sa, eb, hh)
        for j, sec in enumerate(t):
            k = ids.get(sec)
            if k is None:
                continue
            M[i, k] = 1
            J[i, k] = (j + 0.5) / len(t)
            Q[i, k] = len(t)
    inside = ((a[:, None] <= ts) & (b[:, None] > ts)).astype(float)
    acc = w @ M
    any_ = np.min(np.where(M, x[:, None], 100.0), axis=0)
    all_ = np.min(np.where(M, 100.0, x[:, None]), axis=0)
    wm = w[0] @ inside

    def features(V):
        avg = w[0] @ V / np.maximum(acc[0], 1e-6)
        return (avg, np.sqrt(np.maximum(0, w[0] @ (V**2) / np.maximum(acc[0], 1e-6) - avg**2)))

    return np.column_stack(
        [acc.T, any_, all_, wm, acc[0] / np.maximum(wm, 1.0e-6), *features(J), *features(Q)]
    )


def process(v):
    st = time.monotonic()
    h = phraw(v)
    n = dur(v)
    assert len(h) == n == len(set(h))
    hh = [int(h[i], 16) for i in range(n)]
    stats = []
    for mode in E["sets"]:
        q = layout(v, "many_" + mode)
        data = []
        for r in q:
            s, e = r["start"], r["end"]
            assert fast(s, e, hh) == [t for t, k in candidates(s, e, n, h)]
            frame = np.array(r["t"])
            a = exposure(r, n, hh, False)
            b = exposure(r, n, hh, True)
            c = 0.1 * a[:, 0] + 0.9 * b[:, 0]
            data.append(
                np.column_stack(
                    [
                        a[:, 0],
                        b[:, 0],
                        c,
                        a[:, 1:],
                        b[:, 1:],
                        b[:, 0] - a[:, 0],
                        np.minimum(frame % 5, (-frame) % 5),
                        np.log(0.05 + c),
                    ]
                )
            )
        out = np.vstack(data).astype("f4")
        assert len(out) == len(flat(q)) and np.isfinite(out).all() and out[:, :3].max() <= 1.00001
        save(DIR / mode / f"{v}.npz", exposure=out, t=flat(q))
        stats.append((mode, out.shape))
    print(v, len(stats), round(time.monotonic() - st, 1), flush=True)
    return stats


def values(v, mode, q):
    with np.load(DIR / mode / f"{v}.npz") as a:
        assert np.array_equal(a["t"], flat(q))
        return a["exposure"]


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        r = list(pool.map(process, VERS))
    dump(
        DIR / "meta.json",
        dict(spec=sha(ROOT / "exposure_plan.json"), parts=dict(zip(VERS, r))),
        True,
    )
