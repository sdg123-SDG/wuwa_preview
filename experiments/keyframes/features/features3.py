"""Candidate features with no frame annotations, no manually assigned topics and no manual titles."""

from base3 import *
from seconds3 import stack, cum, mean, shift, text_vectors, normalize
from pixels3 import ph, pxpath
from metrics3 import ham
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from concurrent.futures import ProcessPoolExecutor
import argparse, time


def load_sec(v):
    with np.load(ROOT / f"seconds/{v}.npz") as z:
        return dict(z)


def catparts(parts):
    return {k: np.vstack(v) for k, v in parts.items()}


def check(parts, n):
    for k, a in parts.items():
        assert len(a) == n and a.ndim == 2 and np.isfinite(a).all(), k


def represent(D, i):
    # Pair distances to all other candidates
    rows = len(D)
    j = np.arange(rows)
    nn = D + np.eye(rows) * 1e6
    a = nn.min(1) if rows > 1 else np.zeros(rows)
    return stack(
        D.mean(1),
        D.std(1),
        D.max(1),
        a,
        D[j, np.maximum(0, j - 1)],
        D[j, np.minimum(j + 1, rows - 1)],
        D[:, 0],
        D[:, -1],
        D[:, i],
        np.abs(D - D.mean(0, keepdims=True)).mean(1),
    )


def positions(r, T):
    s = r["start"]
    e = r["end"]
    d = e - s
    t = np.array(r["t"])
    n = len(t)
    j = np.arange(n)
    a = t - s
    b = e - t
    u = (a + 0.5) / d
    g = (j + 0.5) / n
    prev = np.diff(np.r_[s, t])
    fut = np.diff(np.r_[t, e])
    add = lambda x: np.full(n, x)
    return stack(
        u,
        abs(u - 0.5),
        a,
        b,
        j,
        j[::-1],
        g,
        abs(g - 0.5),
        r["cut"],
        prev,
        fut,
        prev + fut,
        np.minimum(prev, fut),
        np.maximum(prev, fut),
        fut / (prev + fut),
        np.minimum(a, b),
        add(n),
        add(d),
        add(n / d),
        add(float(n == 36)),
        t / T,
        abs(t / T - 0.5),
        np.log1p(a),
        np.log1p(b),
        np.log1p(prev),
        np.log1p(fut),
        np.abs(g - u),
        u - g,
        np.diff(np.r_[s, s, t])[:-1],
        np.diff(np.r_[t, e, e])[1:],
    )


def neighbor(x):
    return stack(x.mean(1), x.max(1), x.std(1))


def matrix_stats(x):
    return stack(x - x.mean(0), x - x.max(0), (rankdata(x, axis=0) - 0.5) / len(x))


def standardized(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-5)


def relative(x):
    return stack(
        standardized(x),
        x - x[np.maximum(0, np.arange(len(x)) - 1)],
        x - x[np.minimum(len(x) - 1, np.arange(len(x)) + 1)],
    )


def txt_match(q, v):
    sub, scr = text_vectors(v)
    # overlap between card text and all subtitles / screen words from a chapter
    out = []
    for r in q:
        t = np.array(r["t"])
        d = slice(r["start"], r["end"])
        seq = []
        for xx, yy in ((scr, scr), (scr, sub), (sub, sub), (sub, scr)):
            C = (xx[t] @ yy[d].T).toarray()
            D = (xx[t] @ yy[t].T).toarray()
            np.fill_diagonal(D, 0)
            seq += [neighbor(C), neighbor(D), (C > 0.25).sum(1), (C > 0.65).sum(1)]
        out.append(stack(*seq))
    return np.vstack(out)


def static(v, mode="ref", write=True, rows=None):
    q = rows if rows is not None else layout(v, mode)
    T = dur(v)
    tt = flat(q)
    z = load_sec(v)
    h = ph(v)
    tmb = z.pop("tiny").astype("f4") / 255
    with np.load(pxpath(v)) as x:
        hist = np.sqrt(x["hist"])
        edge = x["edge"][:, 1:12].reshape(T, -1).astype("f4") / 255
    px = tmb[:, 1:15, 1:-1].reshape(T, -1)
    layout_only = {k: x[tt] for k, x in z.items()}
    layout_only["match"] = txt_match(q, v)
    visual = z["visual"][:, [0, 1, 2, 4, 5, 9, 10, 16, 30, 31, 33, 44]]
    jump = z["motion"][:, [0, 1, 4, 5, 6, 32, 33, 36, 37, 41, 42, 46, 47, 80, 88, 100]]
    occ = z["ocr"][
        :,
        [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 15, 16, 17, 20, 21, 22, 24, 25, 30, 32, 33, 39, 51],
    ]
    vb = stack(visual, jump, z["sound"][:, [0, 2, 4]])
    tb = stack(occ, z["transcript"][:, [0, 1, 2, 4, 6, 10, 60, 61, 63, 66, 67, 70, 71]])
    bins = defaultdict(list)
    for r in q:
        t = np.array(r["t"])
        ids = slice(r["start"], r["end"])
        n = len(t)
        pos = positions(r, T)
        bins["position"].append(pos)
        D = ham(h[t])
        z0 = np.abs(t[:, None] - t[None, :])
        i = np.argmin(abs(pos[:, 0] - 0.5))
        obs = [represent(D, i)]
        dist = np.bitwise_count(h[t, None] ^ h[ids][None, :])
        obs += [neighbor(dist)]
        for level in [7, 12, 18, 24]:
            occu = D < level
            real = dist < level
            obs.extend(
                [
                    occu.mean(1),
                    real.mean(1),
                    np.log1p(real.sum(1)),
                    np.where(occu, z0, 0).max(1),
                    np.tril(occu, -1).sum(1),
                    np.triu(occu, 1).sum(1),
                ]
            )
        for a, m in ((px, "cityblock"), (hist, "euclidean"), (edge, "cityblock")):
            b = a[t]
            den = b.shape[1] if m == "cityblock" else 1.0
            pair = cdist(b, b, metric=m) / den
            centroid = np.mean(abs(b - a[ids].mean(0)), 1)
            obs.extend([represent(pair, i), centroid, np.std(b - a[ids].mean(0), 1)])
        bins["represent"].append(stack(*obs))
        vv = stack(vb[t], pos[:, 9:14], obs[0][:, [0, 3, 4, 5]], obs[1][:, 0])
        ww = stack(tb[t])
        bins["vrel"].append(matrix_stats(vv))
        bins["trel"].append(matrix_stats(ww))
        bins["vchange"].append(relative(vv[:, [0, 3, 5, 9, 12, 13, 14, 15, 18, 22, 32, 33]]))
        bins["tchange"].append(relative(ww[:, [1, 2, 3, 4, 8, 9, 12, 15, 17, 25, 27]]))
    out = {**layout_only, **catparts(bins)}
    check(out, len(tt))
    if write:
        save(ROOT / "features" / mode / (v + ".npz"), t=tt, **out)
    return out


def upstream(tr, v):
    from transfer import profiles
    from branch import proba

    role, change = profiles("isolated", "counts", v, tr)
    post = proba("isolated", v, tr, "plain")
    allowed = tuple(x for x in tr if x != v)
    assert len(allowed) in (6, 7) and v not in allowed
    return role, change, post, allowed


def outpath(mode, v, allowed):
    return ROOT / "cross" / mode / v / (fitname(allowed) + ".npz")


def cross(v, mode, tr, force=False, rows=None, write=True, *, profiles_override=None):
    if profiles_override is not None:
        assert not write
    q = rows if rows is not None else layout(v, mode)
    t = flat(q)
    allowed = tuple(x for x in tr if x != v)
    target = outpath(mode, v, allowed)
    if write and target.is_file() and not force:
        return
    role, change, post, allowed = (
        upstream(tr, v) if profiles_override is None else profiles_override
    )
    assert tuple(allowed) == tuple(x for x in tr if x != v)
    ct = role[:, 34:51]
    pr = role[:, :17]
    key = [i for i in range(17) if i != 10]
    count = np.expm1(ct[:, key])

    def info(z):
        idx = np.argsort(z, axis=1)
        return stack(
            z.max(1),
            z.sum(1),
            (z > 0.3).sum(1),
            (z > 0.7).sum(1),
            z.max(1) - np.take_along_axis(z, idx[:, [-2]], axis=1).ravel(),
        )

    P = pr[:, key]
    objs = stack(
        info(P),
        info(count),
        P.sum(1) / (pr.sum(1) + 1e-7),
        P.max(1) - pr[:, 10],
        pr[:, 10],
        ct[:, 10],
        (P * count).sum(1),
        np.sum(pr * (1 - pr), axis=1),
    )
    Z = stack(
        objs, mean(objs, 4), objs - mean(objs, 8), objs - shift(objs, -1), objs - shift(objs, 1)
    )
    result = defaultdict(list)
    for r in q:
        ii = np.array(r["t"])
        s, e = r["start"], r["end"]
        idx = slice(s, e)

        def ctx(z):
            d = z[ii]
            avg = z[idx].mean(0)
            mx = z[idx].max(0)
            supp = (z[idx] > 0.3).mean(0)
            return stack(
                d @ avg,
                d @ mx,
                d @ supp,
                np.mean(abs(d - avg), axis=1),
                np.mean(abs(d - mx), axis=1),
                (d @ (1 - supp)),
                ((d > 0.3) & (d >= mx - 0.02)).sum(1),
                np.mean(abs(d - d.mean(0)), axis=1),
            )

        rc = stack(ctx(P), ctx(count), matrix_stats(objs[ii]))
        m = post[idx].mean(0)
        pt = post[ii]
        pc = stack(
            pt,
            info(pt),
            pt @ m,
            pt[:, np.argmax(m)],
            (pt.argmax(1) == np.argmax(m)),
            ctx(post),
            np.broadcast_to(m, pt.shape),
            np.max(m) * np.ones(len(ii)),
        )
        result["rcontext"].append(rc)
        result["topic"].append(pc)
    res = dict(role=role[t], rprofile=Z[t], rdelta=change[t], **catparts(result))
    check(res, len(t))
    if write:
        save(target, t=t, episode=v, train=allowed, **res)
    return res


def independent(job):
    v, mode = job
    return {k: x.shape[1] for k, x in static(v, mode).items()}


def joint(job):
    v, mode, tr, force = job
    cross(v, mode, tr, force)
    return 1


def run(modes, force=False):
    with ProcessPoolExecutor(9) as pool:
        jobs = [(v, mode) for v in VERS for mode in modes]
        print("independent", list(pool.map(independent, jobs))[0], flush=True)
        tasks = {}
        for v, mode in jobs:
            for test in VERS:
                tr, val = split(test)
                if mode != "ref" and v != test:
                    continue
                allow = tuple(a for a in tr if a != v)
                assert not set(allow) & {test, val, v}
                tasks[(mode, v, allow)] = (v, mode, tr, force)
        print("fold-specific", sum(pool.map(joint, tasks.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="*", default=["ref", "auto"])
    p.add_argument("--force", action="store_true")
    o = p.parse_args()
    run(o.modes, o.force)
