"""Offline single-episode features, no topic or block labels. All views use OpenOCR only."""

from common import *
from lexicon import norm
from scipy import sparse
from scipy.ndimage import uniform_filter1d, gaussian_filter1d, maximum_filter1d
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
from concurrent.futures import ProcessPoolExecutor


def window(x, r):
    return uniform_filter1d(x, size=2 * r + 1, axis=0, mode="nearest")


def moving(v, d):
    return v[np.clip(np.arange(len(v)) + d, 0, len(v) - 1)]


def prepost(x, r):
    c = np.vstack((np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype="f8")))
    t = np.arange(len(x))
    a = np.maximum(0, t - r)
    b = np.minimum(len(x), t + r)
    p = (c[t] - c[a]) / np.maximum(1, t - a)[:, None]
    q = (c[b] - c[t]) / (b - t)[:, None]
    p[0] = q[0]
    return p.astype("f4"), q.astype("f4")


def nov(x, rads=(1, 4, 10, 22, 45, 85), unit=True):
    # Cosine and squared maximum mean discrepancy of the two local windows.
    x = np.asarray(x, "f4")
    if unit:
        x = normalize(x)
    out = []
    for r in rads:
        a, b = prepost(x, r)
        ab = (a * b).sum(1)
        aa = np.square(a).sum(1)
        bb = np.square(b).sum(1)
        cos = (1 - (ab + 1e-6) / np.sqrt((aa + 1e-6) * (bb + 1e-6))).clip(0.0, 2.0)
        mmd = np.maximum(aa + bb - 2 * ab, 0)
        out.extend((cos, mmd, aa, bb, aa - bb))
    return np.column_stack(out).astype("f4")


def delta(x, starts=(3, 10, 26)):
    parts = []
    for r in starts:
        a, b = prepost(x, r)
        parts.extend((a, b, b - a))
    return np.column_stack(parts).astype("f4")


def timing(n):
    t = np.arange(n)
    return np.column_stack(
        (
            t / n,
            1 - t / n,
            np.sin(np.pi * t / n),
            np.cos(np.pi * t / n),
            np.exp(-t / 200),
            np.exp(-(n - t) / 180),
            np.exp(-t / 800),
            np.exp(-(n - t) / 600),
        )
    ).astype("f4")


def collect_docs(words, ix, sub, n, conf, local):
    result = []
    for mask in (sub, ~sub):
        lines = [[] for _ in range(n)]
        for i in np.flatnonzero(mask & (conf > 0.55)):
            s = norm(words[i])
            if len(s) >= 2:
                lines[ix[i]].append(s)
        result.append([" ".join(v) for v in lines])
    return result


def rowhash(strings, k):
    return (
        HashingVectorizer(
            analyzer="char",
            ngram_range=(1, 2),
            lowercase=False,
            n_features=k,
            dtype=np.float32,
            binary=True,
            norm="l2",
            alternate_sign=False,
        )
        .transform(strings)
        .toarray()
    )


def per_sec(t, values, n, method="max"):
    z = np.zeros((n, values.shape[1]), "f4")
    fn = np.maximum.at if method == "max" else np.add.at
    fn(z, t, values)
    return z


def encode(spec, inspect_only=False):
    mode, v = spec
    dest = ROOT / "timeline" / mode
    output = dest / (v + ".npz")
    if not inspect_only and output.exists():
        return mode, v, "cached"
    d = dict(np.load(ROOT / "features" / mode / f"{v}.npz"))
    t = d["t"]
    s = d["sub"]
    con = d["local"][:, 10]
    x = d["local"]
    words = read(ROOT / "features" / mode / f"{v}.json")
    with np.load(PREP / f"v{v}.npz") as src:
        av = src["x"].astype("f4")
    im = visual_input(v, len(av)).astype("f4")
    n = len(im)
    assert n == len(av) == len(d["scr"])
    talk, screen = collect_docs(words, t, s, n, con, x)
    sc = rowhash(screen, 1024)
    sb = rowhash(talk, 1024)
    if not inspect_only:
        dump(dest / (v + ".json"), [talk, screen])
    layout = np.column_stack(
        (
            np.ones(len(t)),
            s,
            (~s),
            con > 0.8,
            x[:, 6],
            x[:, 7],
            x[:, 8],
            x[:, 7] > 0.06,
            x[:, 5] < 0.2,
            x[:, 5] > 0.8,
            x[:, 4] < 0.22,
            x[:, 4] > 0.78,
            d["links"] >= 0,
            x[:, 26],
            x[:, 27],
            x[:, 28],
            (x[:, 5] < 0.84) & (x[:, 7] > 0.035) & (con > 0.8),
            np.minimum(d["freq"][:, 0], 8),
            d["freq"][:, 4],
        )
    )
    ly = np.column_stack(
        [
            np.log1p(per_sec(t, layout.astype("f4"), n, "sum")),
            per_sec(t, layout[:, 4:].astype("f4"), n),
        ]
    )
    cues = np.column_stack((d["scr"], d["talk"]))
    img0 = av[:, :180]
    audio = av[:, 540:591]
    rgb = img0[:, :96]
    edge = img0[:, 144:]
    basic = np.column_stack(
        (
            rgb.mean(1),
            rgb.std(1),
            edge.mean(1),
            edge.std(1),
            np.max(img0[:, 96:144], axis=1),
            audio[:, -3:],
            audio[:, :24].mean(1),
            audio[:, 24:48].mean(1),
            ly[:, 0:4],
            ly[:, 16],
            (im * moving(im, -1)).sum(1),
            (im * moving(im, -4)).sum(1),
            (sc * moving(sc, -1)).sum(1),
            (sb * moving(sb, -1)).sum(1),
            (np.abs(moving(rgb, -1) - rgb)).mean(1),
            np.abs(moving(audio, -1) - audio).mean(1),
            np.abs(moving(ly, -1) - ly).mean(1),
        )
    )
    vnov = np.column_stack(
        [
            nov(im),
            nov(im - im.mean(0)),
            nov(img0),
            nov(edge),
            nov(audio),
            nov(audio - audio.mean(0)),
        ]
    )
    tnov = np.column_stack([nov(z) for z in (sc, sb, ly, d["scr"], d["talk"])])
    stats = delta(basic, (3, 9, 24))
    assert all(np.isfinite(m).all() for m in [ly, cues, basic, vnov, tnov, stats])
    result = dict(
        layout=ly,
        cues=cues,
        basic=basic.astype("f4"),
        vnov=vnov,
        tnov=tnov,
        stats=stats,
        clock=timing(n),
    )
    if inspect_only:
        return result, (talk, screen)
    save(output, **result)
    return (
        v,
        n,
        round(np.mean([len(w) > 0 for w in talk]), 3),
        round(np.mean([len(w) > 0 for w in screen]), 3),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=8) as pool:
        for s in pool.map(encode, [(m, v) for m in sys.argv[1:] for v in VERS]):
            print(s, flush=True)
