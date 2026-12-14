"""Lightweight visual self-supervision for Experiment 3. No externally learned parameters.
SimCLR-inspired within-batch contrast plus a separately trained temporal variation.
"""

from base3 import *
from pixels3 import pxpath, ph
import torch, math, time, argparse, cv2
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor

C = read(ROOT / "contrast_plan.json")
VIS = ROOT / "contrast"
H, W = 32, 56
cv2.setNumThreads(1)


def block(i, j, stride):
    return nn.Sequential(
        nn.Conv2d(i, j, 3, stride, padding=1, bias=False), nn.BatchNorm2d(j), nn.SiLU()
    )


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            block(3, 16, 2),
            block(16, 24, 2),
            block(24, 32, 2),
            block(32, 48, 1),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(288, 64, bias=False),
            nn.BatchNorm1d(64),
        )
        self.project = nn.Sequential(
            nn.Linear(64, 96, bias=False), nn.BatchNorm1d(96), nn.SiLU(), nn.Linear(96, 48)
        )

    def forward(self, x):
        f = self.stem(x)
        return F.normalize(self.project(f), dim=1)


def images(v):
    with np.load(pxpath(v)) as z:
        x = z["image"]
        a = np.stack([cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) for im in x])
    return torch.from_numpy(a.copy()).permute(0, 3, 1, 2)


def augment(a):
    n = len(a)
    rnd = lambda *shape: torch.rand((n, *shape))
    y = a.float() * (1.0 / 255.0)
    # Small view changes preserve framing and readable layout.
    crop = 1.0 - 0.2 * rnd(1)
    scale = crop + 0.08 * (rnd(2) - 0.5)
    p = torch.zeros(n, 2, 3)
    p[:, 0, 0] = scale[:, 0]
    p[:, 1, 1] = scale[:, 1]
    p[:, :, 2] = (2 * rnd(2) - 1) * (1.0 - scale)
    grid = F.affine_grid(p, y.shape, align_corners=False)
    y = F.grid_sample(y, grid, padding_mode="border", align_corners=False)
    mono = y.mean(1, keepdim=True)
    sat = (rnd(1, 1, 1) > 0.16).float() * (0.5 + rnd(1, 1, 1))
    y = mono + (y - mono) * sat
    y = (
        (y - 0.5) * (0.65 + 0.7 * rnd(1, 1, 1))
        + 0.5
        + (rnd(1, 1, 1) - 0.5) * 0.25
        + (rnd(3, 1, 1) - 0.5) * 0.18
    )
    h = torch.arange(H)[None, :] / H
    w = torch.arange(W)[None, :] / W
    keep = (
        (abs(h - rnd(1)) < 0.10)[:, :, None]
        & (abs(w - rnd(1)) < 0.11)[:, None, :]
        & (rnd(1, 1) < 0.35)
    )
    y = torch.where(keep[:, None], 0.45, y).clip(0.0, 1.0)
    return ((y - 0.45) * 4.0).contiguous(memory_format=torch.channels_last)


def prep(tr):
    HH = []
    frames = []
    ids = []
    nexts = []
    prevs = []
    base = 0
    for v in tr:
        a = images(v)
        h = ph(v)
        assert len(a) == len(h)
        t = np.arange(len(h))
        near = np.bitwise_count(h[1:] ^ h[:-1]) <= C["near_hash"]
        ids.append(t + base)
        nexts.append(t + base + np.r_[near, False])
        prevs.append(t + base - np.r_[False, near])
        frames.append(a)
        base += len(t)
        HH.append(h)
    return torch.cat(frames), [torch.as_tensor(np.concatenate(q)) for q in (ids, nexts, prevs)]


def newmodel():
    torch.manual_seed(C["seed"])
    return Encoder().to(memory_format=torch.channels_last)


@torch.no_grad()
def export(model, out, seq, metadata):
    model.eval()
    torch.save(model.state_dict(), out / "model.pt")
    # Reload the exported checkpoint before transforming any episode.
    m = newmodel()
    m.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True))
    m.eval()
    stats = []
    for v in seq:
        a = images(v)
        pred = []
        for b in a.split(256):
            norm = ((b.float() / 255.0 - 0.45) * 4.0).contiguous(memory_format=torch.channels_last)
            pred.append(m.stem(norm))
        z = torch.cat(pred, 0).numpy()
        assert z.shape == (dur(v), 64) and np.isfinite(z).all()
        save(out / (v + ".npz"), f=z, episode=v, owner=metadata["test"], train=metadata["train"])
        stats.append(dict(episode=v, n=len(z), std=float(z.std(0).mean())))
    metadata.update(
        sha=sha(out / "model.pt"), predictions=stats, protocol=sha(ROOT / "contrast_plan.json")
    )
    dump(out / "fit.json", metadata, True)


def fit(job):
    v, kind, threads = job
    tr, val = split(v)
    start = time.monotonic()
    assert v not in tr and val not in tr and len(tr) == 7
    out = VIS / kind / v
    out.mkdir(parents=True, exist_ok=True)
    if (out / "fit.json").exists():
        spec = read(out / "fit.json")
        assert spec["protocol"] == sha(ROOT / "contrast_plan.json") and spec["sha"] == sha(
            out / "model.pt"
        )
        return spec["parameters"]
    with threadpool_limits(limits=threads):
        torch.set_num_threads(threads)
        model = newmodel()
        losses = []
        npar = sum(p.numel() for p in model.parameters())
        if kind != "random":
            assert kind in ("still", "temporal")
            x, (ix, nx, px) = prep(tr)
            bs = C["batch"]
            nt = C["batches"]
            epochs = C["epochs"]
            opt = torch.optim.AdamW(model.parameters(), lr=0.0028, weight_decay=1.0e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, epochs * nt, eta_min=0.00010
            )
            mask = torch.eye(2 * bs, dtype=torch.bool)
            targets = (torch.arange(2 * bs) + bs) % (2 * bs)
            for epoch in range(epochs):
                st = []
                model.train()
                picks = torch.randperm(len(ix))[: bs * nt].reshape(nt, bs)
                for ids in picks:
                    p = torch.rand(bs)
                    other = torch.where(p < 0.4, nx[ids], torch.where(p > 0.6, px[ids], ids))
                    if kind == "still":
                        other = ids
                    sample = augment(x[torch.cat([ids, other])])
                    z = model(sample)
                    sim = (z @ z.T / C["temp"]).masked_fill(mask, -100.0)
                    loss = F.cross_entropy(sim, targets)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    scheduler.step()
                    st.append(
                        [
                            float(loss.detach()),
                            float((sim.detach().argmax(1) == targets).float().mean()),
                            float((other != ids).float().mean()),
                        ]
                    )
                row = np.mean(st, axis=0)
                assert np.isfinite(row).all()
                losses.append(row.tolist())
                if epoch in [0, 4, 9, epochs - 1]:
                    print(
                        v,
                        kind,
                        epoch + 1,
                        row.round(4),
                        round(time.monotonic() - start, 2),
                        flush=True,
                    )
        metadata = dict(
            model=kind,
            train=tr,
            valid=val,
            test=v,
            seed=C["seed"],
            parameters=npar,
            encoder_parameters=sum(p.numel() for p in model.stem.parameters()),
            epochs=losses,
            fit_seconds=round(time.monotonic() - start, 2),
        )
        export(model, out, VERS, metadata)
    return npar


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kinds", nargs="+", default=["temporal", "still", "random"])
    p.add_argument("--episodes", nargs="+", default=VERS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--jobs", type=int, default=9)
    a = p.parse_args()
    jobs = [(v, k, a.threads) for k in a.kinds for v in a.episodes]
    with ProcessPoolExecutor(a.jobs) as pool:
        print("complete", list(pool.map(fit, jobs)))
