"""Compact convolutional listwise rankers. CPU training, no external checkpoints."""

from nets3 import *
from pixels3 import pxpath
import cv2

cv2.setNumThreads(1)
IMH = 32
IMW = 56


@lru_cache(maxsize=11)
def maps(v):
    with np.load(pxpath(v)) as z:
        x = z["image"]
        n = len(x)
        small = np.stack([cv2.resize(im, (IMW, IMH), interpolation=cv2.INTER_AREA) for im in x])
    si = small.astype("i2")
    tm = np.stack(
        [
            np.abs(np.diff(si, axis=0, prepend=si[:1])).mean(3),
            np.abs(np.diff(si, axis=0, append=si[-1:])).mean(3),
        ],
        axis=-1,
    )
    with np.load(UP / f"features/isolated/{v}.npz") as z:
        tt = z["t"]
        b = z["B"]
        sub = z["sub"]
        conf = z["local"][:, 10]
    Z = np.zeros((n, IMH, IMW, 2), dtype="u1")
    for t, (x0, y0, x1, y1), s, c in zip(tt, b, sub, conf):
        if c < 0.32:
            continue
        xl, yl = max(0, int(x0 * IMW)), max(0, int(y0 * IMH))
        xr, yr = min(IMW, int(x1 * IMW + 0.99)), min(IMH, int(y1 * IMH + 0.99))
        Z[t, yl:yr, xl:xr, int(s)] = int(np.clip(c * 255, 0, 255))
    return np.concatenate([small, tm.astype("u1"), Z], axis=3)


def images(group, variant):
    a = []
    for v in group.vs:
        rows = [q for q in group.q if q["v"] == v]
        a.append(maps(v)[flat(rows)])
    x = np.concatenate(a)
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    return x[:, :3] if variant == "rgb" else x


def stemblock(a, b, stride):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=1, stride=stride, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Conv(nn.Module):
    def __init__(self, channels, tab=0, r=64):
        super().__init__()
        self.cnn = nn.Sequential(
            stemblock(channels, 16, 2),
            stemblock(16, 24, 2),
            stemblock(24, 24, 1),
            stemblock(24, 40, 2),
            stemblock(40, 48, 1),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(48 * 6, r),
            nn.LayerNorm(r),
            nn.GELU(),
        )
        self.mix = (
            nn.Sequential(nn.Dropout(0.2), nn.Linear(tab, r), nn.LayerNorm(r), nn.GELU())
            if tab
            else None
        )
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear((4 if tab else 3) * r, r),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(r, 1),
        )

    def forward(self, imgs, tab, mask):
        p = self.cnn(imgs)
        i = torch.zeros((*mask.shape, p.shape[1]), dtype=p.dtype, device=p.device)
        i[mask] = p
        avg = i.sum(1, keepdim=True) / mask.sum(1)[:, None, None]
        peak = i.masked_fill(~mask[:, :, None], -100).amax(1, keepdim=True)
        features = [i, i - avg, i - peak]
        if self.mix is not None:
            features.append(self.mix(tab))
        return self.head(torch.cat(features, 2)).squeeze(2).masked_fill(~mask, -100.0)


def normimg(x):
    m = x.new_tensor([113, 115, 117, 23, 23, 20, 9][: x.shape[1]], dtype=torch.float)[:, None, None]
    s = x.new_tensor([65, 65, 65, 35, 35, 80, 70][: x.shape[1]], dtype=torch.float)[:, None, None]
    return ((x.float() - m) / s).contiguous(memory_format=torch.channels_last)


def conv_data(g, x, im):
    m = np.arange(36)[None, :] < g.lengths[:, None]
    ix = g.pad(np.arange(len(g.t)), 0)
    return torch.from_numpy(x), torch.from_numpy(ix), torch.from_numpy(m), im


def batch_score(net, d, k, aug=False):
    x, ix, mask, im = d
    mask = mask[k]
    s = ix[k]
    ii = s[mask]
    content = normimg(im[ii])
    if aug:
        # Small photometric jitter shared by all frames of the batch. No mirroring of OCR.
        content[:, :3] = content[:, :3] * (0.9 + 0.2 * torch.rand(())) + 0.11 * torch.randn(
            (1, 3, 1, 1)
        )
    return net(content, x[s], mask)


def infer(net, d):
    net.eval()
    with torch.no_grad():
        y = torch.cat([batch_score(net, d, slice(i, i + 20)) for i in range(0, len(d[1]), 20)])
        return y[d[2]].numpy()


def conv_seed(g, d, cfg, Y, epochs, seed, loss, lr=2e-3, batch=24):
    torch.manual_seed(seed)
    net = Conv(**cfg).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epochs), 0.0001)
    a, b = Y
    val = []
    states = []
    for ep in range(1, max(epochs) + 1):
        net.train()
        for j in torch.randperm(len(a)).split(batch):
            opt.zero_grad(set_to_none=True)
            score = batch_score(net, d["fit"], j, True)
            cost = rankloss(score, a[j], b[j], loss)
            cost.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
        schedule.step()
        if ep in epochs:
            val.append(infer(net, d["val"]))
            states.append(copy.deepcopy(net.state_dict()))
    return val, states


def conv_fit(g, test, family, variant, seedlist, epochs, loss="mix", view="brief"):
    use = variant in ("hybrid", "fused")
    xx = {k: q.matrix(view)[0] for k, q in g.items()}
    names = g["val"].matrix(view)[1]
    xx, mu, sd = prep(xx["fit"], xx)
    dat = {k: conv_data(q, xx[k], images(q, variant)) for k, q in g.items()}
    Y = tuple(torch.from_numpy(v) for v in weights_for(g["fit"], loss))
    cfg = dict(channels=dat["fit"][3].shape[1], tab=len(names) if use else 0)
    model = "conv_" + variant
    path = modelpath(family, model, test)
    trials = [conv_seed(g, dat, cfg, Y, epochs, seed, loss) for seed in seedlist]
    metric = [
        quality(np.mean([p[0][i] for p in trials], axis=0), g["val"]) for i in range(len(epochs))
    ]
    win = int(np.argmax(metric))
    net = Conv(**cfg).to(memory_format=torch.channels_last)
    preds = defaultdict(list)
    for seed, (vals, states) in zip(seedlist, trials):
        torch.save(states[win], path / (str(seed) + ".pt"))
        net.load_state_dict(states[win])
        for k in ("val", "test", "auto"):
            preds[k].append(infer(net, dat[k]))
    save(path / "individual.npz", **{k: np.stack(v) for k, v in preds.items()})
    save(path / "normalization.npz", names=names, mu=mu, sd=sd)
    config = dict(
        seeds=seedlist,
        variant=variant,
        model_params=cfg,
        nparam=sum(p.numel() for p in net.parameters()),
        view=view,
        best=epochs[win],
        loss=loss,
        grid=list(zip(epochs, metric)),
    )
    output(family, model, test, g, {k: np.mean(a, 0) for k, a in preds.items()}, config)


def worker(job):
    v, args = job
    opts("cpu")
    torch.set_num_threads(args.threads)
    st = time.monotonic()
    g = fold(v)
    for variant in args.variants:
        if dest(args.family, "conv_" + variant, v).exists() and not args.force:
            continue
        conv_fit(g, v, args.family, variant, args.seeds, args.epochs)
        print(v, variant, round(time.monotonic() - st, 2), flush=True)
    return v


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="*", default=["rgb", "maps", "hybrid"])
    p.add_argument("--seeds", nargs="+", type=int, default=[SEED, 44021, 81769])
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--family", default="conv")
    p.add_argument("--force", action="store_true")
    p.add_argument("--episodes", nargs="+", default=VERS)
    p.add_argument("--epochs", type=int, nargs="+", default=[2, 4, 6, 9, 13, 18, 25])
    args = p.parse_args()
    jobs = [(v, args) for v in args.episodes]
    if args.jobs == 1:
        print(list(map(worker, jobs)))
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            print(list(pool.map(worker, jobs)))
