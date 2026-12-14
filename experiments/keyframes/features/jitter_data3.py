"""Training-only perturbations and unlabeled multi-schedule candidates. Never read held-out labels here."""

from base3 import *
from kf_api import candidates
from features3 import static, stack, catparts
from extra3 import worker
from concurrent.futures import ProcessPoolExecutor
import time

PLAN = read(ROOT / "jitter_plan.json")


def schedule(h, n, s, e, mode):
    if mode == "auto":
        a, b = s, e
    elif mode.startswith("phase"):
        Q = int(mode[5:])
        a = Q * ((s + Q // 2) // Q)
        b = min(n, Q * ((e + Q // 2) // Q))
    else:
        dt = int(mode[5:])
        a = max(0, s + dt)
        b = min(n, e + dt)
    return [(t, int(k == "切")) for t, k in candidates(a, b, n, h) if s <= t < e] if a < b else []


def union(h, n, v, i, s, e):
    variants = []
    stats = {}
    for name in PLAN["views"]:
        work = schedule(h, n, s, e, name) or variants[0]
        variants.append(work)
        l = len(work)
        for j, (t, cut) in enumerate(work):
            if t not in stats:
                stats[t] = []
            prev = t - (work[j - 1][0] if j else s)
            nxt = (work[j + 1][0] if j + 1 < l else e) - t
            stats[t].append(
                [
                    int(cut),
                    j,
                    l - j - 1,
                    (j + 0.5) / l,
                    abs((j + 0.5) / l - 0.5),
                    l,
                    prev,
                    nxt,
                    prev + nxt,
                    min(prev, nxt),
                    nxt / (prev + nxt),
                    int(l >= 36),
                ]
            )
    tt = sorted(stats)
    cut = [int(any(m[0] for m in stats[t])) for t in tt]
    q = dict(v=v, j=i, start=s, end=e, t=tt, cut=cut)
    mat = []
    for t in tt:
        a = np.array(stats[t])
        seen = []
        g = []
        for u in variants:
            by = dict(u)
            at = np.array(list(by))
            close = np.min(abs(at - t))
            seen.append(float(t in by))
            g.extend(
                [int(t in by), by.get(t, -1), len(u), close, np.count_nonzero(abs(at - t) <= 3)]
            )
        mat.append(
            np.r_[
                len(a),
                np.mean(seen[1:3]),
                np.mean(seen[3:]),
                a.mean(0),
                a.min(0),
                a.max(0),
                a.std(0),
                g,
            ]
        )
    one = dict(q, t=[t for t, _ in variants[0]], cut=[k for _, k in variants[0]])
    return q, np.stack(mat).astype("f4"), one


def shift_boundaries(v, idx):
    ref = layout(v)
    rng = np.random.default_rng(SEED + 100 * idx + int(v[-1]))
    rad = PLAN["jitter"][idx]
    orig = [r["start"] for r in ref] + [ref[-1]["end"]]
    new = [0]
    for a, t, b in zip(orig, orig[1:], orig[2:]):
        lo = max(-rad, -int(0.40 * (t - a)))
        hi = min(rad, int(0.40 * (b - t)))
        new.append(t + int(rng.integers(lo, hi + 1)))
    new.append(orig[-1])
    assert min(np.diff(new)) > 0
    return list(zip(new, new[1:]))


def build_points(v, source, h, n):
    if source.startswith("perturb"):
        edges = shift_boundaries(v, int(source[-1]) - 1)
    else:
        edges = [(r["start"], r["end"]) for r in layout(v, source)]
    group = []
    data = []
    small = []
    for j, (s, e) in enumerate(edges):
        r, feat, original = union(h, n, v, j, s, e)
        group.append(r)
        data.append(feat)
        small.append(original)
    if source in ("auto", "dev_auto"):
        assert small == layout(v, source)
        for r in group:
            assert r["start"] <= min(r["t"]) <= max(r["t"]) < r["end"]
    mode = "many_" + source
    dump(ROOT / "layout" / mode / (v + ".json"), group)
    save(ROOT / "support" / mode / (v + ".npz"), x=np.vstack(data), t=flat(group))
    if source.startswith("perturb"):
        dump(ROOT / "layout" / source / (v + ".json"), small)
    return len(flat(group)), max(len(x["t"]) for x in group)


def build_all(v):
    st = time.monotonic()
    h = phraw(v)
    n = len(h)
    sources = PLAN["train"] + ["auto", "dev_auto"]
    stats = []
    for source in sources:
        stats.append(build_points(v, source, h, n))
    modes = ["many_" + a for a in sources] + PLAN["train"] + ["dev_auto"]
    for mode in modes:
        static(v, mode)
    worker((v, modes, False))
    print(v, round(time.monotonic() - st, 2), flush=True)
    return v, stats


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        counts = dict(pool.map(build_all, VERS))
    dump(
        ROOT / "verification/jitter_layouts.json",
        dict(results=counts, plan=sha(ROOT / "jitter_plan.json")),
        True,
    )
