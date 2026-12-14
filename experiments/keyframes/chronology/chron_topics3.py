"""Learn the plain topic kernel for each chronological train/exclusion group.
The cached Gram blocks consist of pairwise label-free within-video representations.
"""

from chron_roles3 import *
from episode_score import annotations
from scipy.special import softmax
from scipy.interpolate import interp1d
from scipy.linalg import solve
from timebase import window
import branch


def fitpath(tr):
    return WORK / "topics" / fitname(tr)


def learn(job):
    tr, tg = job
    tg = tuple(sorted(tg))
    assert not set(tr) & set(tg)
    idx = read(branch.folder(MODE) / "index.json")
    path = fitpath(tr)
    path.mkdir(parents=True, exist_ok=True)
    a = branch.data_indices(idx, tr)
    y = []
    w = []
    assert set(branch.FAMILIES["plain"]) == {"av", "pos", "cues", "sub", "scr"}
    for v in tr:
        labels, _ = annotations(v)
        g = branch.grids(len(labels))
        y.append(window(np.eye(len(TOPICS), dtype="f4")[labels], 2)[g])
        sw = np.flatnonzero(np.diff(labels)) + 1
        w.append(np.where(np.min(np.abs(g[:, None] - sw), axis=1) <= 4, 0.4, 1.0))
    y = np.vstack(y)
    mass = y.sum(0)
    wt = np.concatenate(w) * (y @ (np.median(mass) / np.maximum(1.0, mass)) ** 0.3)
    m = branch.matrices(MODE, "plain")
    W = branch.FAMILIES["plain"]
    with threadpool_limits(limits=1):
        K = branch.gram_block(m, W, a, a)
        K.flat[:: len(a) + 1] += 0.4 / wt
        coef = solve(K, y, assume_a="pos", overwrite_a=True, check_finite=False)
        save(path / "ridge.npz", coef=coef, train=tr, tg=tg)
        for v in tg:
            n = dur(v)
            g = branch.grids(n)
            ids = branch.data_indices(idx, (v,))
            out = branch.gram_block(m, W, ids, a) @ coef
            f = interp1d(
                g, out, axis=0, kind="linear", bounds_error=False, fill_value=(out[0], out[-1])
            )
            p = softmax(7.0 * f(np.arange(n)).astype("f4"), axis=1)
            assert np.isfinite(p).all() and np.allclose(p.sum(1), 1.0, atol=1.0e-6)
            save(path / f"{v}.npz", train=tr, v=v, p=p)
    print(fitname(tr), len(a), len(tg), flush=True)
    return dict(train=tr, targets=tg)


def profiles(tr, v):
    a = tuple(x for x in tr if x != v)
    p, c = role(tr, v)
    with np.load(fitpath(a) / f"{v}.npz") as z:
        assert a == tuple(z["train"]) and v == str(z["v"])
        return p, c, z["p"], a


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        reports = list(pool.map(learn, groups0().items()))
    dump(
        WORK / "topics/index.json",
        dict(rows=reports, plan=sha(ROOT / "chrono_stress_plan.json")),
        True,
    )
