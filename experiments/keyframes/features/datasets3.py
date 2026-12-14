"""Build per-fold arrays from features. Inference loader has no access to relevance or manual chapter labels."""

from base3 import *
from metrics3 import disc
import argparse
from dataclasses import dataclass

A = "position"
V = "position visual motion quality sound represent vrel vchange"
O = V + " ocr transcript match cues trel tchange"
R = O + " role rprofile rdelta rcontext"
F = R + " topic"
VIEWS = {
    "time": A,
    "vision": V,
    "text": O,
    "role": R,
    "full": F,
    "static": "position visual sound",
    "ocr": "position ocr transcript cues match trel tchange",
    "tiny": F,
    "brief": F,
    "core": F,
    "lean": F,
}
PICK = {
    "position": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 13, 16, 17, 18, 19, 20],
    "visual": [0, 1, 2, 4, 5, 8, 9, 10, 13, 16, 22, 30, 31, 33, 35, 44, 49],
    "motion": [
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        12,
        13,
        16,
        17,
        20,
        21,
        32,
        33,
        36,
        37,
        41,
        42,
        46,
        47,
        51,
        52,
        59,
        60,
        71,
        72,
        88,
        90,
        96,
        98,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
    ],
    "quality": [0, 3, 5, 9, 10, 12, 15, 17, 21, 22, 24, 29, 30, 33, 34],
    "sound": [0, 1, 2, 3, 5, 7, 9, 10, 14, 16, 21, 22],
    "represent": [
        0,
        1,
        3,
        4,
        5,
        6,
        7,
        10,
        13,
        14,
        16,
        19,
        20,
        22,
        23,
        24,
        25,
        26,
        31,
        32,
        37,
        40,
        41,
        42,
        47,
        49,
        52,
        53,
        54,
        59,
        61,
        64,
        65,
        66,
        71,
    ],
    "vrel": [
        0,
        3,
        5,
        9,
        12,
        13,
        14,
        15,
        22,
        32,
        33,
        41,
        46,
        50,
        53,
        56,
        74,
        82,
        85,
        87,
        91,
        94,
        97,
        104,
        115,
        122,
    ],
    "ocr": [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        15,
        16,
        17,
        18,
        20,
        21,
        22,
        24,
        25,
        26,
        30,
        32,
        33,
        35,
        39,
        40,
        43,
        44,
        46,
        47,
        48,
        49,
        50,
        51,
        52,
        53,
    ],
    "transcript": [
        0,
        1,
        2,
        4,
        6,
        10,
        12,
        13,
        14,
        16,
        17,
        20,
        24,
        25,
        28,
        35,
        36,
        37,
        38,
        40,
        48,
        49,
        50,
        52,
        60,
        61,
        63,
        65,
        67,
        69,
        70,
        71,
        73,
        77,
        79,
        81,
    ],
    "match": [0, 3, 4, 6, 8, 9, 10, 14, 16, 19, 24, 25, 27],
    "trel": [
        0,
        1,
        2,
        3,
        4,
        7,
        8,
        9,
        12,
        15,
        17,
        20,
        25,
        27,
        38,
        40,
        46,
        47,
        57,
        63,
        76,
        78,
        79,
        80,
        84,
        85,
        89,
        92,
        95,
        101,
        103,
    ],
    "role": list(range(17)) + [17, 19, 21, 25, 27, 40, 44],
    "rprofile": list(range(16)) + [16, 20, 22, 24, 27, 28, 31, 32, 34, 38, 40, 42, 44, 46],
    "rcontext": [
        0,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        13,
        16,
        18,
        21,
        27,
        29,
        32,
        33,
        36,
        43,
        48,
        50,
        57,
        58,
    ],
    "rdelta": [0, 1, 5, 6, 10, 11, 15, 20],
    "topic": list(range(13)) + [13, 17, 18, 19, 20, 21, 26, 42],
}
BRIEF = {
    "position": [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 16, 17, 18, 20],
    "visual": [0, 1, 4, 5, 9, 10, 16, 22, 31, 33, 35, 44],
    "motion": [
        0,
        1,
        4,
        5,
        9,
        12,
        13,
        16,
        20,
        32,
        33,
        36,
        37,
        42,
        47,
        52,
        88,
        98,
        104,
        106,
        107,
        108,
        110,
    ],
    "quality": [0, 3, 5, 9, 17, 22, 29],
    "sound": [0, 2, 3, 7, 9, 21],
    "represent": [0, 3, 4, 5, 6, 10, 19, 20, 22, 23, 24, 25, 32, 37, 40, 49, 61],
    "vrel": [0, 5, 9, 13, 15, 33, 46, 50, 53, 74, 87, 91, 97, 115],
    "ocr": [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        10,
        12,
        15,
        17,
        20,
        21,
        22,
        24,
        25,
        26,
        30,
        35,
        39,
        40,
        50,
        51,
        52,
    ],
    "transcript": [0, 1, 2, 4, 10, 12, 14, 17, 24, 36, 40, 48, 52, 60, 61, 63, 67, 70, 71, 77, 79],
    "match": [0, 3, 6, 8, 9, 16, 24, 25],
    "trel": [0, 2, 3, 4, 8, 9, 15, 17, 25, 40, 46, 47, 57, 78, 80, 84, 101],
    "role": list(range(17)),
    "rprofile": [0, 1, 2, 3, 5, 10, 11, 12, 14, 16, 18, 27, 32, 38, 44],
    "rcontext": [0, 2, 4, 5, 7, 8, 13, 16, 21, 27, 32, 48, 50],
    "topic": list(range(13)) + [13, 18, 19, 20, 26, 42],
}
EXT = " track local recur comp group context"
VIEWS.update(
    rich=F + EXT,
    baseplus=O + EXT,
    addon=A + EXT,
    gist=F + EXT,
    visionplus=V + " recur comp",
    track=F + " track local group",
    motionless="position visual ocr role topic",
)
ADDITIONAL = {
    "track": [
        0,
        1,
        2,
        3,
        4,
        5,
        7,
        9,
        11,
        14,
        15,
        16,
        21,
        22,
        28,
        30,
        35,
        42,
        49,
        56,
        60,
        63,
        65,
        68,
        72,
        73,
        76,
        80,
        100,
        101,
        104,
        107,
        110,
        113,
        117,
    ],
    "local": [
        0,
        2,
        4,
        6,
        9,
        12,
        13,
        14,
        20,
        21,
        24,
        25,
        28,
        32,
        34,
        48,
        52,
        55,
        59,
        72,
        76,
        79,
        83,
    ],
    "recur": [
        0,
        1,
        3,
        4,
        6,
        8,
        10,
        11,
        13,
        14,
        16,
        17,
        20,
        22,
        24,
        26,
        28,
        30,
        32,
        33,
        36,
        38,
        42,
        46,
    ],
    "comp": [0, 3, 5, 7, 9, 11, 20, 27, 40, 47, 65, 67, 80, 87, 100, 102, 103, 110, 112, 113],
    "group": [
        0,
        1,
        4,
        5,
        7,
        8,
        12,
        13,
        14,
        17,
        18,
        19,
        20,
        21,
        54,
        57,
        58,
        59,
        60,
        61,
        62,
        63,
        94,
        97,
        98,
        99,
        100,
        101,
        102,
        103,
    ],
    "context": [
        0,
        1,
        6,
        11,
        17,
        19,
        21,
        23,
        29,
        31,
        35,
        41,
        43,
        45,
        49,
        57,
        63,
        68,
        74,
        76,
        80,
        88,
        92,
        98,
        114,
        120,
        131,
        133,
        137,
        145,
        149,
    ],
}


def pick(view, part, z):
    if view == "gist":
        return ADDITIONAL.get(part, BRIEF.get(part, []))
    if view in ("tiny", "brief", "lean", "core"):
        if view == "lean" and part in ["role", "topic", "rprofile", "rdelta", "rcontext"]:
            return []
        return (BRIEF if view in ("brief", "lean") else PICK).get(part, [])
    return list(range(z.shape[1]))


def layoutparts(v, mode, tr):
    t = flat(layout(v, mode))
    allowed = tuple(x for x in tr if x != v)
    with np.load(ROOT / "features" / mode / (v + ".npz")) as f:
        assert np.array_equal(f["t"], t)
        z = {k: f[k] for k in f.files if k != "t"}
    with np.load(ROOT / "cross" / mode / v / (fitname(allowed) + ".npz")) as f:
        assert (
            tuple(f["train"]) == allowed
            and v not in allowed
            and str(f["episode"]) == v
            and np.array_equal(f["t"], t)
        )
        z.update({k: f[k] for k in f.files if k not in ("t", "train", "episode")})
    if (ROOT / "extra" / mode / (v + ".npz")).exists():
        with np.load(ROOT / "extra" / mode / (v + ".npz")) as f:
            assert np.array_equal(f["t"], t)
            z.update({k: f[k] for k in f.files if k != "t"})
    return z


def select(z, view):
    vals = []
    names = []
    for part in VIEWS[view].split():
        p = pick(view, part, z[part])
        vals.append(z[part][:, p])
        names.extend(f"{part}_{i:03d}" for i in p)
    return np.column_stack(vals), tuple(names)


@dataclass
class Group:
    vs: tuple
    q: list
    parts: dict
    truth: object = None

    def matrix(self, view):
        x, names = select(self.parts, view)
        assert len(self.t) == len(x) and np.isfinite(x).all()
        return x, names

    @property
    def t(self):
        return flat(self.q)

    @property
    def lengths(self):
        return np.array([len(r["t"]) for r in self.q], dtype=np.int32)

    @property
    def y(self):
        return flat(self.truth, "g").astype(int)

    @property
    def index(self):
        return np.arange(len(self.q)).repeat(self.lengths)

    def pad(self, y, fill=-100.0, length=36):
        a = np.full((len(self.q), length) + y.shape[1:], fill, dtype=y.dtype)
        a[np.arange(length)[None, :] < self.lengths[:, None]] = y
        return a

    def target(self):
        y = self.pad(self.y, 0)
        g = 2.0**y - 1.0
        ide = (np.sort(g, axis=1)[:, ::-1][:, :3] @ disc).clip(1.0)
        return g / ide[:, None]


def data(vs, tr, mode="ref", supervise=False):
    assert not supervise or mode == "ref"
    q = []
    d = defaultdict(list)
    both = []
    labs = []
    for v in vs:
        rows = layout(v, mode)
        z = layoutparts(v, mode, tr)
        if supervise:
            b = np.array([r["status"] == "B" for r in refs(v)])
            mask = b[np.repeat(np.arange(len(rows)), [len(r["t"]) for r in rows])]
            rows = [q0 for i, q0 in enumerate(rows) if b[i]]
            labs.extend(test_labs(v, True))
            z = {k: a[mask] for k, a in z.items()}
        for k, a in z.items():
            d[k].append(a)
        q.extend(rows)
    if supervise:
        assert np.array_equal(flat(q), flat(labs)) and all(r["status"] == "B" for r in labs)
        assert all(r["start"] == m["start"] and r["v"] == m["v"] for r, m in zip(q, labs))
    return Group(tuple(vs), q, {k: np.vstack(v) for k, v in d.items()}, labs if supervise else None)


def fold(test):
    tr, val = split(test)
    assert not set(tr) & {test, val}
    return {
        "fit": data(tr, tr, supervise=True),
        "val": data([val], tr, supervise=True),
        "test": data([test], tr),
        "auto": data([test], tr, "auto"),
    }


def quality(scores, val):
    idx = np.argsort(-val.pad(scores), axis=1, kind="stable")[:, :3]
    return float((np.take_along_axis(val.target(), idx, axis=1) @ disc).mean())


def dest(fam, model, test):
    return ROOT / "scores" / fam / model / (test + ".npz")


def output(fam, model, test, groups, scores, config, weights=None):
    tr, val = split(test)
    values = {}
    for splitname, x in scores.items():
        g = groups[splitname]
        assert x.shape == (len(g.t),) and np.isfinite(x).all()
        values[splitname] = x.astype("f4")
        values[splitname + "_t"] = g.t
    save(dest(fam, model, test), train=tr, valid=val, held=test, **values)
    dump(
        dest(fam, model, test).with_suffix(".json"),
        dict(
            test=test,
            validation=val,
            train=tr,
            model=model,
            val_n3=quality(scores["val"], groups["val"]),
            **config,
        ),
    )


def modelpath(fam, model, test):
    p = ROOT / "models" / fam / model / test
    p.mkdir(parents=True, exist_ok=True)
    return p


def prep(x, b):
    avg = x.mean(0, dtype="f8").astype("f4")
    s = x.std(0, dtype="f8").astype("f4").clip(1e-4)
    return {k: ((a - avg) / s).clip(-4, 4).astype("f4") for k, a in b.items()}, avg, s


if __name__ == "__main__":
    g = fold(VERS[0])
    print([(k, len(a.q), len(a.t)) for k, a in g.items()])
    for name in VIEWS:
        print(name, g["val"].matrix(name)[0].shape)
