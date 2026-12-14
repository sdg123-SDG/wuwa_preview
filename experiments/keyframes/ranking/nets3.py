"""Lightweight supervised sequence, set and frame rankers trained from scratch on entire chapters."""

from datasets3 import *
import time, copy, math
from concurrent.futures import ProcessPoolExecutor
import torch
from torch import nn
import torch.nn.functional as fn
from metrics3 import h, ham


class AttentionBlock(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.n0 = nn.LayerNorm(d)
        self.n1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(d * 2, d)
        )
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        k = self.n0(x)
        y, _ = self.att(k, k, k, key_padding_mask=~mask, need_weights=False)
        x = x + self.drop(y)
        return x + self.drop(self.ff(self.n1(x)))


class Block(nn.Module):
    def __init__(self, d, r):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.net = nn.Sequential(
            nn.Conv1d(d, d, 3, dilation=r, padding=r),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(d, d, 1),
        )

    def forward(self, x, mask):
        return x + self.net((self.n(x) * mask[:, :, None]).transpose(1, 2)).transpose(1, 2)


class LocalGlobal(nn.Module):
    """PGL-SUM-inspired, shared QKV with all-chapter and time-local heads; normalized absolute position."""

    def __init__(self, d, drop):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.n = nn.LayerNorm(d)
        self.n1 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d)
        )
        self.drop = nn.Dropout(drop)
        self.p = nn.Linear(10, d, bias=False)
        self.register_buffer("k", torch.tensor([1.0, 2.0, 3.0, 4.0, 8.0]) * math.pi)

    def forward(self, x, m):
        B, N, D = x.shape
        t = torch.arange(N, device=x.device)
        length = m.sum(1)
        pos = (t[None, :] + 0.5) / length[:, None]
        angle = pos[:, :, None] * self.k
        pe = self.p(torch.cat([angle.sin(), angle.cos()], 2))
        i = self.n(x) + 0.3 * pe
        q, k, v = self.qkv(i).reshape(B, N, 3, 4, D // 4).permute(2, 0, 3, 1, 4).unbind(0)
        w = (q @ k.transpose(-2, -1)) / math.sqrt(D // 4)
        distance = (t[:, None] - t[None, :]).abs()
        radii = torch.stack(
            [length, length, (length // 5).clamp_min(2), torch.full_like(length, 2)], 1
        )
        block = (distance[None, None] > radii[:, :, None, None]) | (~m[:, None, None, :])
        weights = w.masked_fill(block, -1e4).softmax(3)
        h = self.out((weights @ v).transpose(1, 2).reshape(B, N, D))
        x = x + self.drop(h)
        return x + self.drop(self.ff(self.n1(x)))


class Net(nn.Module):
    def __init__(self, p, arch="bilstm", dim=64, drop=0.3):
        super().__init__()
        self.arch = arch
        self.embed = nn.Sequential(
            nn.Dropout(0.13), nn.Linear(p, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(drop)
        )
        if arch in ("bilstm", "bigru"):
            self.rnn = (nn.LSTM if arch == "bilstm" else nn.GRU)(
                dim, dim // 2, batch_first=True, bidirectional=True
            )
            self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Dropout(drop))
        elif arch == "set":
            self.blocks = nn.ModuleList(AttentionBlock(dim, drop) for j in range(2))
        elif arch == "pgl":
            self.blocks = nn.ModuleList(LocalGlobal(dim, drop) for j in range(2))
        elif arch == "tcn":
            self.blocks = nn.ModuleList(Block(dim, r) for r in (1, 2, 4))
        elif arch == "deep":
            self.fuse = nn.Sequential(
                nn.Linear(dim * 3, dim), nn.GELU(), nn.Dropout(drop), nn.Linear(dim, dim)
            )
        elif arch == "mlp":
            self.fuse = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(drop))
        else:
            raise ValueError(arch)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))

    def forward(self, x, mask):
        x = self.embed(x) * mask[:, :, None]
        if self.arch in ("bilstm", "bigru"):
            # Padding is zeroed before recurrence and excluded from every loss. The array length is fixed.
            y = self.rnn(x)[0]
            x = x + self.fuse(torch.cat((x, y), 2))
        elif self.arch in ("set", "tcn", "pgl"):
            for m in self.blocks:
                x = m(x, mask)
        elif self.arch == "deep":
            y = x.masked_fill(~mask[:, :, None], -1e3).amax(1, keepdim=True)
            z = x.sum(1, keepdim=True) / mask.sum(1)[:, None, None]
            x = x + self.fuse(torch.cat([x, y.expand_as(x), z.expand_as(x)], 2))
        else:
            x = x + self.fuse(x)
        return self.out(x).squeeze(-1).masked_fill(~mask, -100.0)


def weights_for(fit, loss):
    y = fit.pad(fit.y, 0)
    mask = np.arange(36)[None, :] < fit.lengths[:, None]
    w = ((y[:, :, None] > 0) & (y[:, None, :] == 0) & mask[:, None, :]).astype("f4")
    soft = (2.0**y - 1.0).astype("f4")
    if loss in ("near", "smooth"):
        for i, r in enumerate(fit.q):
            n = len(r["t"])
            dist = ham(h(r["v"])[r["t"]])
            w[i, :n, :n] *= np.clip(dist / 18.0, 0.2, 1.0)
            if loss == "smooth":
                b = np.flatnonzero(y[i] > 0)
                rel = np.exp(-np.square(dist[:, b].astype("f") / 9.0)).max(1)
                soft[i, :n] = np.maximum(0.35 * rel, soft[i, :n] / np.max(soft[i]))
    target = soft / soft.sum(1, keepdims=True)
    w = w / np.maximum(w.sum((1, 2), keepdims=True), 1.0)
    return target, w


def rankloss(s, target, w, loss="mix"):
    listwise = -(fn.log_softmax(s, dim=1) * target).sum(1)
    if loss == "list":
        return listwise.mean()
    if loss == "top":
        # A differentiable estimate of discounted hits via a relaxed ranking, optimized only on the training pool.
        rr = 1.0 + (torch.sigmoid((s[:, None, :] - s[:, :, None]) / 0.58)).sum(2) - 0.5
        gain = (target > 0).float()
        val = (gain * torch.sigmoid((3.5 - rr) / 0.64) / torch.log2(1 + rr)).sum(1)
        return (0.40 * listwise - 0.60 * val).mean()
    if loss == "pu":
        po = target > 0
        neg = (s > -99.0) & ~po
        a = (fn.softplus(-s) * po).sum(1) / po.sum(1).clamp_min(1)
        b = (fn.softplus(s) * neg).sum(1) / neg.sum(1).clamp_min(1)
        return (0.55 * listwise + 0.25 * a + 0.45 * b).mean()
    diff = s[:, None, :] - s[:, :, None]
    if loss == "lamb":
        rank = torch.argsort(torch.argsort(-s.detach(), dim=1), dim=1)
        disc = (1.0 / torch.log2(rank.float() + 2.0)) * (rank < 3)
        w = w * (disc[:, :, None] - disc[:, None, :]).abs()
        w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-6)
    pair = (fn.softplus(diff) * w).sum((1, 2))
    if loss == "pair":
        return pair.mean()
    return (0.65 * listwise + 0.35 * pair).mean()


def loaders(g, xx, loss, device):
    dat = {}
    for k, group in g.items():
        pad = group.pad(xx[k], 0.0)
        mask = np.arange(pad.shape[1])[None, :] < group.lengths[:, None]
        dat[k] = (torch.as_tensor(pad, device=device), torch.as_tensor(mask, device=device))
    return dat, tuple(torch.as_tensor(v, device=device) for v in weights_for(g["fit"], loss))


def predict(net, dat):
    net.eval()
    with torch.no_grad():
        x, m = dat
        return net(x, m)[m].detach().cpu().numpy()


def fitseed(H, device, model_conf, dat, Y, loss, epochs, seed, batch, lr):
    torch.manual_seed(seed)
    prng = np.random.default_rng(seed)
    net = Net(**model_conf).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs), lr * 0.06)
    x, m = dat["fit"]
    a, b = Y
    preds = {}
    weights = {}
    trace = []
    for epoch in range(1, max(epochs) + 1):
        net.train()
        running = 0.0
        order = prng.permutation(len(x))
        for i in range(0, len(x), batch):
            ix = torch.as_tensor(order[i : i + batch], device=device)
            opt.zero_grad(set_to_none=True)
            s = net(x[ix], m[ix])
            cost = rankloss(s, a[ix], b[ix], loss)
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            running += cost.detach() * len(ix)
        schedule.step()
        if epoch in epochs:
            y = predict(net, dat["val"])
            preds[epoch] = y
            trace.append([epoch, float(running / len(order)), quality(y, H)])
            weights[epoch] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return preds, weights, trace


def fitnet(
    g,
    test,
    family,
    model,
    seedlist,
    epochs,
    device,
    dim=64,
    drop=0.3,
    batch=48,
    lr=0.0025,
    transform=None,
    alias=None,
):
    arch, view, loss = model.split("_")
    xx = {k: d.matrix(view)[0] for k, d in g.items()}
    names = g["val"].matrix(view)[1]
    if transform is not None:
        xx, names = transform(g, xx, names)
    cfg = dict(p=len(names), arch=arch, dim=dim, drop=drop)
    xx, mu, sd = prep(xx["fit"], xx)
    dat, Y = loaders(g, xx, loss, device)
    path = modelpath(family, alias or model, test)
    trials = [
        fitseed(g["val"], device, cfg, dat, Y, loss, epochs, seed, batch, lr) for seed in seedlist
    ]
    val = np.array([quality(np.mean([r[0][k] for r in trials], axis=0), g["val"]) for k in epochs])
    e = epochs[int(np.argmax(val))]
    outputs = defaultdict(list)
    net = Net(**cfg).to(device)
    npar = sum(p.numel() for p in net.parameters())
    for (pred, w, tr), seed in zip(trials, seedlist):
        state = w[e]
        net.load_state_dict(state)
        torch.save(state, path / (str(seed) + ".pt"))
        for t in ("val", "test", "auto"):
            outputs[t].append(predict(net, dat[t]))
    save(path / "normalization.npz", names=names, mu=mu, sd=sd)
    save(path / "individual.npz", **{k: np.stack(v) for k, v in outputs.items()})
    config = dict(
        view=view,
        seeds=seedlist,
        model_params=cfg,
        nparam=npar,
        objective=loss,
        lr=lr,
        batch=batch,
        epochs=epochs,
        curves=[r[2] for r in trials],
        chosen=e,
        valcurve=val.tolist(),
    )
    output(
        family, alias or model, test, g, {k: np.mean(a, axis=0) for k, a in outputs.items()}, config
    )


def opts(device):
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.startswith("cuda"):
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        # Small inputs, use the explicit math attention kernel for consistency.
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)


def work(job):
    v, plans, fam, args = job
    opts(args.device)
    t = time.monotonic()
    g = fold(v)
    for m in plans:
        if not args.force and dest(fam, m, v).exists():
            continue
        fitnet(g, v, fam, m, args.seeds, args.steps, args.device, dim=args.dim, lr=args.lr)
        print(v, m, round(time.monotonic() - t, 1), flush=True)
    return v


def main():
    initial = read(ROOT / "first_plan.json")["neural"]
    p = argparse.ArgumentParser()
    p.add_argument("plans", nargs="*", default=["bilstm_brief_mix", "set_brief_mix"])
    p.add_argument("--family", default="first")
    p.add_argument("--device", default="cpu")
    p.add_argument("--force", action="store_true")
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--seeds", nargs="+", type=int, default=initial["seed"])
    p.add_argument("--steps", nargs="+", type=int, default=initial["steps"])
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--episodes", nargs="+", default=VERS)
    a = p.parse_args()
    tasks = [(v, a.plans, a.family, a) for v in a.episodes]
    if a.jobs == 1:
        list(map(work, tasks))
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            print(list(pool.map(work, tasks)))


if __name__ == "__main__":
    main()
