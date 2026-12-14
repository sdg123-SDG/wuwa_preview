"""Small per-block networks from scratch. Edges use OCR geometry only, including unlabelled neighbors."""

from common import *
from block_model import aligned, apply_links, Basis, weights, C
from block_score import collect, summary, old_predictions, delta
from formats import flags, resolve
from side import match_ids
from sklearn.preprocessing import normalize
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F

KNEAR = 7


def neighbors(mode, d):
    rows = []
    neighbors = []
    features = []
    masks = []
    offset = 0
    by = {k: [] for k in ("local", "near", "freq", "env", "words")}
    for v in VERS:
        root = ROOT / "features" / mode
        mapping = match_ids(mode, v)
        data = dict(np.load(root / f"{v}.npz"))
        t = data["t"]
        b = data["B"]
        chosen = np.unique([t[j] for j in mapping.values()])
        ix = np.flatnonzero(np.isin(t, chosen))
        lookup = {i: j + offset for j, i in enumerate(ix)}
        offset += len(ix)
        for key in by:
            arr = data[key] if key != "words" else np.asarray(read(root / f"{v}.json"))
            by[key].append(arr[ix])
        for ref, j in mapping.items():
            group = np.flatnonzero(t == t[j])
            c = b[group]
            mid = (c[:, :2] + c[:, 2:]) * 0.5
            dx, dy = (mid - (b[j, :2] + b[j, 2:]) * 0.5).T
            left = c[:, 0] - b[j, 0]
            right = c[:, 2] - b[j, 2]
            wratio = np.log((c[:, 2] - c[:, 0] + 0.005) / (b[j, 2] - b[j, 0] + 0.005))
            hratio = np.log((c[:, 3] - c[:, 1] + 0.005) / (b[j, 3] - b[j, 1] + 0.005))
            dist = np.hypot(dx, dy)
            alignment = np.minimum(abs(dx), np.minimum(abs(left), abs(right)))
            cost = dist + 0.4 * alignment
            cost[group == j] = -1.0
            ids = np.argsort(cost, kind="stable")[:KNEAR]
            assert group[ids[0]] == j
            phi = np.column_stack(
                (
                    dx,
                    dy,
                    left,
                    right,
                    wratio,
                    hratio,
                    dist,
                    alignment,
                    abs(dy) < 0.022,
                    alignment < 0.024,
                    dy > 0.0,
                    dx > 0.0,
                )
            ).astype("f4")
            edge = np.pad(phi[ids], ((0, KNEAR - len(ids)), (0, 0)))
            z = [lookup[k] for k in group[ids]]
            neighbors.append(z + [0] * (KNEAR - len(z)))
            features.append(edge)
            masks.append(np.arange(KNEAR) < len(z))
            rows.append(ref)
    assert np.array_equal(d["ix"], rows)
    return (
        {k: np.concatenate(a) for k, a in by.items()},
        np.array(neighbors),
        np.stack(features),
        np.stack(masks),
    )


def scaled(basis, raw):
    m = basis.matrix(raw)
    return np.column_stack(
        [
            normalize(m[k]) * w
            for k, w in zip(("local", "near", "freq", "env", "lex"), (1.4, 1.4, 0.4, 1.3, 0.88))
        ]
    ).astype("f4")


class Graph(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        d = 72
        self.encoder = nn.Sequential(
            nn.Dropout(0.15), nn.Linear(width, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.19)
        )
        if kind != "mlp":
            self.rel = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
            self.transform = nn.Linear(d, d)
            self.merge = nn.Sequential(
                nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.23)
            )
            if kind == "attention":
                self.q = nn.Linear(d, d)
                self.k = nn.Linear(d, d)
        self.tail = nn.Sequential(
            nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(0.22), nn.Linear(d, C)
        )
        self.skip = nn.Linear(d, C)

    def forward(self, X, edge, phi, mask):
        if self.kind == "mlp":
            h = self.encoder(X[edge[:, 0]])
        else:
            hidden = self.encoder(X[edge])
            h = hidden[:, 0, :]
            z = self.transform(hidden) + self.rel(phi)
            if self.kind == "set":
                agg = z.masked_fill(~mask[:, :, None], -1e4).max(1)[0]
            else:
                N, L, D = z.shape
                q = self.q(h).reshape(N, 1, 3, D // 3)
                k = self.k(z).reshape(N, L, 3, D // 3)
                weight = (
                    ((q * k).sum(-1) / (D // 3) ** 0.5)
                    .masked_fill(~mask[:, :, None], -1e4)
                    .softmax(1)
                )
                agg = (weight[:, :, :, None] * z.reshape(N, L, 3, D // 3)).sum(1).reshape(N, D)
            h = h + 0.6 * self.merge(torch.cat((h, agg), 1))
        return self.tail(h) + self.skip(h)


def fit_one(job, *, export=None, training=None, targets=None, seed=None):
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mode, test = job
    root = ROOT / "graph" / mode
    if export is None and (root / (test + ".npz")).exists():
        return test, "cached"
    d = aligned(mode)
    raw, neighbors0, phi, mask = neighbors(mode, d)
    tr, val = split(test)
    if training is not None:
        tr = training
    if seed is None:
        seed = SEED + int(test[-1])
    i = np.flatnonzero(np.isin(d["v"], tr) & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], (test, val) if targets is None else targets))
    basis = Basis(d, i)
    basis.scale.pop("img")
    X = torch.from_numpy(scaled(basis, raw))
    edge = torch.from_numpy(neighbors0)
    F0 = torch.from_numpy(phi)
    active = torch.from_numpy(mask)
    y = torch.tensor(d["y"], dtype=torch.long)
    wt = torch.zeros(len(y))
    wt[i] = torch.tensor(weights(d, i, 0.5, 0.0), dtype=torch.float32)
    train = torch.from_numpy(i)
    query = torch.from_numpy(q)
    seen = torch.bincount(y[train], minlength=C) > 0
    tag, cls = flags(d)
    out = {}
    params = {}
    states = {}
    for kind in ("mlp", "set", "attention"):
        torch.manual_seed(seed)
        net = Graph(X.shape[1], kind)
        params[kind] = sum(m.numel() for m in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 42, eta_min=0.00023)

        def logits(ids):
            return net(X, edge[ids], F0[ids], active[ids]).masked_fill(~seen[None, :], -1e4)

        frames = []
        states[kind] = []
        for ep in range(42):
            net.train()
            for ids in train[torch.randperm(len(train))].split(128):
                z = logits(ids)
                loss = (F.cross_entropy(z, y[ids], reduction="none") * wt[ids]).sum() / wt[
                    ids
                ].sum()
                loss += 0.025 * (torch.logsumexp(z, dim=-1) - 5.0).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
                opt.step()
            sched.step()
            if ep in [11, 22, 32, 41]:
                net.eval()
                if export is not None:
                    states[kind].append(
                        {k: v.detach().clone() for k, v in net.state_dict().items()}
                    )
                with torch.inference_mode():
                    frames.append(
                        torch.cat([logits(ids).softmax(1) for ids in query.split(128)]).numpy()
                    )
        p = np.mean(frames, axis=0)
        out[kind] = p
        out[kind + "_counts"] = resolve(apply_links(p, d["links"][q]), tag[q], cls[q], "counts")
    out["mean"] = np.mean([out[k] for k in ("mlp_counts", "set_counts", "attention_counts")], 0)
    if export is not None:
        import joblib

        tmp = export.with_suffix(".tmp")
        joblib.dump(
            dict(
                weights=states,
                basis=basis,
                seen=seen.numpy(),
                seed=seed,
                train=tr,
                mode=mode,
                params=params,
            ),
            tmp,
            compress=1,
        )
        tmp.replace(export)
        return params
    z = np.load(ROOT / "sweep" / mode / f"{test}.npz")
    assert np.array_equal(q, z["q"])
    out["mixed"] = (out["mean"] + z["context"]) * 0.5
    dump(
        root / (test + ".json"),
        dict(train=tr, valid=val, parameters=params, seed=SEED + int(test[-1])),
    )
    save(root / (test + ".npz"), q=q, train=tr, val=val, **out)
    return test, params


if __name__ == "__main__":
    mode = sys.argv[1]
    with ProcessPoolExecutor(max_workers=9) as pool:
        for r in pool.map(fit_one, [(mode, v) for v in VERS]):
            print(r, flush=True)
    g = gold()
    p, choices = collect("graph", mode, include_links=False)
    m = {k: summary(g, y) for k, y in p.items()}
    dest = ROOT / "graph" / mode
    dump(dest / "scores.json", m)
    dump(dest / "valid.json", choices)
    save(dest / "heldout.npz", **p)
    print([(k, round(v["end"], 4), v["correct"]) for k, v in m.items()])
