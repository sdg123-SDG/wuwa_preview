"""Label-free features for whole offline episodes. Keys are frame indices and OpenOCR order."""

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import uniform_filter1d
from common import *
from lexicon import keywords, norm, pattern, K
from screen import union_frames, geometry, nonempty, map_targets
from cues import get_links


def records(v, mode):
    if (ROOT / "reads" / mode / (v + ".json")).exists():
        yield from read(ROOT / "reads" / mode / (v + ".json"))
    elif mode == "s960":
        for r in frames(v):
            yield dict(r, blocks=nonempty(r))
    else:
        seq = (f for p in sorted((ROOT / "native" / v).glob("*.json")) for f in read(p))
        for a, b in zip(frames(v), seq, strict=True):
            assert a["second"] == b["second"]
            if mode == "native":
                yield union_frames(b, a)
            elif mode == "s1280":
                yield dict(b, blocks=nonempty(b))
            elif mode == "dual":
                yield union_frames(a, b)
            else:
                raise KeyError(mode)


def frame_x(f):
    items = f["blocks"]
    words = [b["text"].strip() for b in items]
    n = len(words)
    B = geometry(items, f)
    if n == 0:
        return
    center = (B[:, :2] + B[:, 2:]) / 2
    wh = B[:, 2:] - B[:, :2]
    x, y = center.T
    w, h = wh.T
    conf = np.asarray([[b["rec_confidence"], b["det_confidence"]] for b in items])
    lex = np.stack([keywords(s) for s in words])
    lengths = np.array([max(1, len(norm(s))) for s in words])
    sub = (
        (abs(x - 0.5) < 0.185)
        & (y > 0.845)
        & (y < 0.977)
        & (lengths >= 2)
        & (h < 0.099)
        & (lex[:, 10] + lex[:, 30] < 1)
    )
    links = np.full(n, -1, dtype="i2")
    for _, j, c, _ in get_links(words, B):
        links[j] = CLASSES.index(c)
    for j, b in enumerate(items):
        if "glyph_link" in b:
            links[j] = CLASSES.index(b["glyph_link"])
    xx = x[None, :] - x[:, None]
    yy = y[None, :] - y[:, None]
    left = abs(B[None, :, 0] - B[:, None, 0])
    right = abs(B[None, :, 2] - B[:, None, 2])
    gap = np.maximum(abs(xx) - (w[None, :] + w[:, None]) * 0.5, 0.0)
    samecol = np.minimum(np.minimum(left, right), abs(xx))
    cost = np.hypot(xx, yy * 0.75) + np.eye(n) * 3
    near = cost.argmin(1)
    dist = cost.min(1).clip(0, 1)
    pos = (yy < 0) & (yy > -0.20)
    above = pos * np.exp(-samecol / 0.105 + yy / 0.125)
    row = (xx < 0) & (abs(yy) < 0.05)
    side = row * np.exp(-gap / 0.105 - abs(yy) / 0.034)
    below = above.T
    within = np.maximum(above, side)
    geom = np.column_stack(
        (
            B,
            x,
            y,
            w,
            h,
            w * h,
            w / np.maximum(h, 0.005),
            conf,
            w / lengths,
            w / lengths / np.maximum(h, 0.006),
            abs(x - 0.5),
            abs(y - 0.5),
            x * (1 - x),
            y * (1 - y),
            B[:, 0] < 0.18,
            B[:, 2] > 0.8,
            y < 0.15,
            y > 0.85,
            (x > 0.69) & (y < 0.20),
            y > 0.94,
            abs(x - 0.5) < 0.09,
            sub,
        )
    )
    structural = np.column_stack(
        (
            np.full(n, np.log1p(n)),
            dist,
            (yy < 0).mean(1),
            (xx < 0).mean(1),
            (w[:, None] < w).mean(1),
            (h[:, None] < h).mean(1),
            h / h.max().clip(0.005),
            h / h.mean().clip(0.005),
            w / w.max().clip(0.005),
            (lengths[:, None] < lengths).mean(1),
            (abs(yy) < 0.023).sum(1),
            (samecol < 0.027).sum(1),
            (cost < 0.125).sum(1),
            above.max(1),
            below.max(1),
            side.max(1),
            side.max(0),
            xx[np.arange(n), near],
            yy[np.arange(n), near],
            h[near],
            w[near],
            links >= 0,
        )
    )
    local = np.column_stack((geom, np.asarray([pattern(s) for s in words])))
    cue_map = np.eye(len(CLASSES))[links] * (links >= 0)[:, None]
    nearby = np.column_stack(
        (
            structural,
            cue_map,
            np.broadcast_to(lex.max(0), (n, K)),
            np.log1p(np.broadcast_to(lex.sum(0), (n, K))),
            (within[:, :, None] * lex).max(1),
            (below[:, :, None] * lex).max(1),
            lex[near] * (dist[:, None] < 0.35),
            (np.exp(-cost / 0.14) @ lex),
        )
    )
    return words, B, links, sub, local, nearby, lex


def context(words, ts, box, flags, desc, sub, N):
    def window(x, w):
        return uniform_filter1d(x.astype("f4"), 2 * w + 1, axis=0, mode="nearest").clip(0)

    screen = np.zeros((N, K), "f4")
    talk = screen.copy()
    np.maximum.at(screen, ts[~sub], desc[~sub])
    np.maximum.at(talk, ts[sub], desc[sub])
    center = np.round((box[:, :2] + box[:, 2:]) * [6, 5]).astype(int)
    cleaned = [norm(s) for s in words]
    location = center[:, 0] * 12 + center[:, 1]

    def stats(seq):
        groups = defaultdict(list)
        for i, key in enumerate(seq):
            groups[key].append(i)
        result = np.zeros((len(seq), 8), "f4")
        for ids in groups.values():
            if len(ids) < 2:
                continue
            t = ts[ids]
            d = np.diff(t)
            result[ids] = np.column_stack(
                (
                    np.full(len(t), np.log(len(ids))),
                    np.log1p(t - t[0]),
                    np.log1p(t[-1] - t),
                    np.exp(-np.r_[100, d] / 4),
                    np.exp(-np.r_[d, 100] / 4),
                    np.log1p(np.searchsorted(t, t + 10, side="right") - np.searchsorted(t, t - 10)),
                    np.log1p(np.searchsorted(t, t + 60, side="right") - np.searchsorted(t, t - 60)),
                    np.full(len(t), np.log1p((d > 20).sum())),
                )
            )
        return result

    freq = stats(cleaned)
    seat = stats(location)
    both = stats(list(zip(cleaned, location)))
    grams = [set(s[j : j + 2] for j in range(max(1, len(s) - 1))) for s in cleaned]
    counts = Counter(w for a in grams for w in a)
    tally = [
        (max(counts[w] for w in a), sum(counts[w] for w in a) / len(a), min(counts[w] for w in a))
        for a in grams
    ]
    local = np.column_stack(
        (freq, seat, both, np.log1p(tally), freq[:, 0] - both[:, 0], seat[:, 0] - both[:, 0])
    )
    env = np.column_stack([np.sqrt(window(x, w)[ts]) for x in [screen, talk] for w in (6, 28)])
    return local, env, screen, talk


def make(pair):
    mode, v = pair
    folder = ROOT / "features" / mode
    path = folder / f"{v}.npz"
    if path.exists():
        return v, "cached"
    ts = []
    words = []
    box = []
    links = []
    sub = []
    direct = []
    near = []
    keys = []
    strings = []
    for t, f in enumerate(records(v, mode)):
        assert t == f["second"]
        if not f["blocks"]:
            continue
        a, b, c, d, e, h, k = frame_x(f)
        ts.extend([t] * len(a))
        words.extend(a)
        for target, z in zip((box, links, sub, direct, near, keys), (b, c, d, e, h, k)):
            target.append(z)
    N = t + 1
    ts = np.array(ts, "i4")
    B = np.concatenate(box)
    sub = np.concatenate(sub)
    keys = np.concatenate(keys)
    direct = np.concatenate(direct).astype("f4")
    near = np.concatenate(near).astype("f4")
    local, env, scr, talk = context(words, ts, B, direct, keys, sub, N)
    assert read(PREP / f"v{v}.json")["seconds"] == N
    dump(folder / f"{v}.json", words)
    save(
        path,
        t=ts,
        B=B,
        sub=sub,
        local=direct,
        near=near,
        freq=local.astype("f4"),
        env=env.astype("f4"),
        lex=keys,
        scr=scr,
        talk=talk,
        links=np.concatenate(links),
    )
    return v, N, len(words), [u.shape[1] for u in (direct, near, local, env)]


def build_aligned(mode):
    # The only point where labels are read. Held-out boxes are never sent into the classifier.
    g = gold()
    reference = np.full(len(g["v"]), -1, "i4")
    rows = defaultdict(list)
    words = []
    ix = []
    for v in VERS:
        folder = ROOT / "features" / mode
        z = np.load(folder / f"{v}.npz")
        words_v = read(folder / f"{v}.json")
        t = z["t"]
        B = z["B"]
        chosen = []
        for s in np.unique(g["t"][g["v"] == v]):
            refs = np.flatnonzero((g["t"] == s) & (g["v"] == v))
            cand = np.flatnonzero(t == s)
            matches = map_targets(g, refs, B[cand])
            for i, j in matches.items():
                reference[i] = len(words) + len(chosen)
                chosen.append(cand[j])
                ix.append(i)
        for k in ("t", "B", "sub", "local", "near", "freq", "env", "lex", "links"):
            rows[k].append(z[k][chosen])
        im = visual_input(v, len(z["scr"]))
        rows["img"].append(im[t[chosen]].astype("f4"))
        words.extend(words_v[j] for j in chosen)
    rows = {k: np.concatenate(m) for k, m in rows.items()}
    assert np.all(reference[ix] == np.arange(len(ix)))
    save(ROOT / "features" / mode / "aligned.npz", **rows, reference=reference, ix=ix)
    dump(ROOT / "features" / mode / "aligned.json", words)
    print(mode, "paired", len(ix), "explicit", sum(g["src"][ix] != "bulk"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="+")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for result in pool.map(make, [(m, v) for m in a.mode for v in VERS]):
            print(result, flush=True)
    for m in a.mode:
        build_aligned(m)
