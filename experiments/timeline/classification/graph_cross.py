"""Train the graph and SVM ensemble in all 63 leakage-safe subsets and run it on whole videos."""

from common import *
from block_graph import Graph, fit_one, scaled, KNEAR
from transfer import (
    profiles,
    verify,
    load_video,
    model_dir,
    compute_profiles,
    raw_preds,
    apply_links,
)
from formats import flags, resolve
from timebase import nov
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import joblib, torch
import argparse
from torch.nn import functional as F


def graph_edges(t, b):
    edges = []
    ph = []
    mask = []
    limits = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
    for u, v in zip(limits, limits[1:]):
        r = b[u:v]
        n = v - u
        mid = (r[:, :2] + r[:, 2:]) * 0.5

        def differences(z):
            return z[None, :] - z[:, None]

        dx, dy = differences(mid[:, 0]), differences(mid[:, 1])
        left, right = differences(r[:, 0]), differences(r[:, 2])
        w = r[:, 2] - r[:, 0] + 0.005
        h = r[:, 3] - r[:, 1] + 0.005
        rw, rh = np.log(w[None, :] / w[:, None]), np.log(h[None, :] / h[:, None])
        dist = np.hypot(dx, dy)
        a = np.minimum(abs(dx), np.minimum(abs(left), abs(right)))
        cost = dist + 0.4 * a
        np.fill_diagonal(cost, -1.0)
        order = np.argsort(cost, axis=1, kind="stable")[:, :KNEAR]
        assert np.all(order[:, 0] == np.arange(n))
        attr = np.stack(
            (dx, dy, left, right, rw, rh, dist, a, abs(dy) < 0.022, a < 0.024, dy > 0, dx > 0),
            axis=2,
        )
        g = attr[np.arange(n)[:, None], order]
        more = max(0, KNEAR - n)
        edges.append(np.pad(order + u, ((0, 0), (0, more))))
        ph.append(np.pad(g, ((0, 0), (0, more), (0, 0))))
        mask.append(np.broadcast_to(np.arange(KNEAR) < n, (n, KNEAR)))
    return np.concatenate(edges), np.concatenate(ph).astype("f4"), np.concatenate(mask)


def prepare(job):
    mode, v = job
    f = model_dir(mode, "graph") / "edges" / (v + ".npz")
    if f.exists():
        return
    src = np.load(ROOT / "features" / mode / (v + ".npz"))
    e, p, m = graph_edges(src["t"], src["B"])
    save(f, e=e, p=p, m=m)


@torch.inference_mode()
def infer_graph(bundle, d, edges):
    # Encode each node once. Neighbors refer back to the per-block, context-free embeddings.
    X = scaled(bundle["basis"], d)
    nodes = torch.from_numpy(X)
    e, phi, mask = [torch.from_numpy(edges[k]) for k in ("e", "p", "m")]
    seen = torch.from_numpy(bundle["seen"])
    tags, classes = flags(d)
    heads = []
    for kind, states in bundle["weights"].items():
        net = Graph(X.shape[1], kind)
        net.eval()
        preds = []
        for state in states:
            net.load_state_dict(state)
            hidden = net.encoder(nodes)
            result = []
            for lo in range(0, len(nodes), 1024):
                s = slice(lo, lo + 1024)
                h = hidden[s]
                if kind != "mlp":
                    z = net.transform(hidden[e[s]]) + net.rel(phi[s])
                    if kind == "set":
                        agg = z.masked_fill(~mask[s][:, :, None], -1e4).max(1)[0]
                    else:
                        n, l, k = z.shape
                        q = net.q(h).reshape(n, 1, 3, k // 3)
                        key = net.k(z).reshape(n, l, 3, k // 3)
                        a = (
                            ((q * key).sum(-1) / (k // 3) ** 0.5)
                            .masked_fill(~mask[s][:, :, None], -1e4)
                            .softmax(1)
                        )
                        agg = (a[:, :, :, None] * z.reshape(n, l, 3, k // 3)).sum(1).reshape(n, k)
                    h = h + 0.6 * net.merge(torch.cat((h, agg), 1))
                f = (net.tail(h) + net.skip(h)).masked_fill(~seen[None, :], -1e4)
                result.append(f.softmax(1))
            preds.append(torch.cat(result).numpy())
        prob = np.mean(preds, axis=0)
        heads.append(resolve(apply_links(prob, d["links"]), tags, classes, "counts"))
    return np.mean(heads, axis=0)


def fit(job):
    mode, tr, tg = job
    torch.set_num_threads(1)
    threadpool_limits(limits=1)
    torch.use_deterministic_algorithms(True)
    name = fitname(tr)
    dest = model_dir(mode, "graph")
    file = dest / (name + ".joblib")
    test = next((q for q in VERS if split(q)[0] == tr), tg[0])
    seed = SEED + int(test[-1]) if len(tr) == 7 else SEED + 100 + sum(1 << int(v[-1]) for v in tr)
    if not file.exists():
        fit_one((mode, test), export=file, training=tr, targets=tg, seed=seed)
    model = joblib.load(file)
    svm = joblib.load(model_dir(mode, "ctx") / (name + ".joblib"))
    assert tuple(model["train"]) == tr and tuple(svm["allowed"]) == tr and model["seed"] == seed
    for v in tg:
        path = dest / v / (name + ".npz")
        if path.exists():
            continue
        assert v not in tr
        d = load_video(mode, v)
        p = infer_graph(model, d, dict(np.load(dest / "edges" / (v + ".npz"))))
        _, q = raw_preds(svm, d)
        r = (p + q) * 0.5
        assert np.allclose(r.sum(1), 1.0, atol=1e-5)
        x = compute_profiles(r, d)
        obj = dict(train=tr, episode=v, x=x, change=nov(x))
        if len(tr) == 7:
            obj["links"] = r
        save(path, **obj)
    return name, len(tg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    model_dir(a.mode, "graph").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(prepare, [(a.mode, v) for v in VERS]))
        jobs = [(a.mode, tr, tg) for tr, tg in groups().items()]
        jobs.sort(key=lambda z: -len(z[1]))
        for j, r in enumerate(pool.map(fit, jobs)):
            if j % 5 == 0:
                print(j + 1, r, flush=True)
    verify(a.mode, "graph")
