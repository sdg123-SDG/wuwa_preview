"""A direct event detector, multi-horizon temporal convolution from scratch."""

import strict_replay
from episode_score import *
import torch
from torch import nn
import torch.nn.functional as TF
from transfer import profiles
from scipy.ndimage import distance_transform_edt
from functools import lru_cache
from deep import configure
from motion import strings
import argparse, time

DEST = ROOT / "microcut"
MODE = "isolated"
OFFSETS = (-8, -4, 0, 4, 8)


@lru_cache(maxsize=10)
def base(v):
    f = DEST / "input" / (v + ".npz")
    if not f.exists():
        src = dict(np.load(ROOT / "timeline" / MODE / (v + ".npz")))
        motion = dict(np.load(ROOT / "motion" / MODE / (v + ".npz")))
        # The text marker series and delay-free change signals only.
        markers = strings(MODE, v)[-1]
        ix = [k for k in range(22) if k not in (15, 16)]
        data = np.column_stack(
            [
                src["basic"][:, ix],
                src["layout"],
                src["cues"],
                markers,
                src["vnov"][:, 60:],
                src["tnov"],
                motion["changes"],
                motion["recurrence"],
            ]
        ).astype("f4")
        assert data.shape[1] == 745 and np.isfinite(data).all(), data.shape
        save(f, x=data)
    with np.load(f) as z:
        return z["x"]


def build(v, train):
    r, change = profiles(MODE, "counts", v, train)
    return np.column_stack([base(v), r, change]).astype("f4")


def labels(v):
    y, c = annotations(v)
    t = np.arange(len(y))
    d = np.min(abs(t[:, None] - c[None, :]), axis=1)
    B = np.column_stack(
        [np.exp(-0.5 * (d[(t + h).clip(0, len(y) - 1)] / 2.6) ** 2) for h in OFFSETS]
    )
    E = np.stack(
        [np.exp(-0.5 * (d / 5.0) ** 2), np.clip(6.0 - d, 0.0, 1.0), np.clip(11.0 - d, 0.0, 1.0)],
        axis=1,
    )
    return np.column_stack([B, E]).astype("f4")


class Res(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Conv1d(c, c, 5, dilation=d, padding=2 * d, bias=False),
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Dropout1d(0.16),
            nn.Conv1d(c, c, 1),
        )

    def forward(self, x):
        return x + self.trunk(x)


class Spot(nn.Module):
    def __init__(self, n, c=48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout1d(0.25),
            nn.Conv1d(n, c, 1),
            *[Res(c, d) for d in (1, 2, 4, 8, 1)],
            nn.BatchNorm1d(c),
            nn.SiLU(),
            nn.Conv1d(c, 8, 1),
        )

    def forward(self, x):
        return self.net(x)


@torch.inference_mode()
def pred(net, x):
    net.eval()
    logits = net(x[None])[0].T.cpu().numpy()
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))).astype("f4")


def project(p):
    # head h trained at t to predict event t+h. Shift its votes forward by h.
    t = np.arange(len(p))
    fine = np.mean([p[(t - h).clip(0, len(p) - 1), i] for i, h in enumerate(OFFSETS)], axis=0)
    z = np.column_stack([fine, p[:, 5], p[:, 6], p[:, 7]])
    return gaussian_filter1d(z, 1.15, axis=0)


def single(v, rep, device):
    tr, val = split(v)
    root = DEST / ("seed" + str(rep)) / v
    out = root / "out.json"
    if out.exists():
        return
    t0 = time.time()
    seed = SEED + 11000 + rep * 100 + int(v[-1])
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    a = {w: build(w, tr) for w in VERS}
    tmp = np.vstack([a[w] for w in tr])
    mu = tmp.mean(0, dtype="f8").astype("f4")
    sd = tmp.std(0, dtype="f8").clip(0.002).astype("f4")
    del tmp

    def cast(x):
        return torch.tensor(x.T.copy(), dtype=torch.float32, device=device)

    X = {w: cast(np.clip((arr - mu) / sd, -5.0, 5.0)) for w, arr in a.items()}
    del a
    Y = {w: cast(labels(w)) for w in tr}
    net = Spot(len(mu)).to(device)
    steps = 330
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.003,
        weight_decay=0.035,
        foreach=False,
        fused=device.startswith("cuda"),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00022)
    pos = torch.tensor([3.0] * 5 + [2.0, 2.0, 1.0], device=device)[:, None]
    # Shifted logits at train time preserve the unweighted Bernoulli probability for inference.
    offset = pos.log()
    diag = []
    best = 1e9
    for it in range(1, steps + 1):
        net.train()
        A = []
        B = []
        for w in rng.choice(tr, 7):
            start = int(rng.integers(0, X[w].size(1) - 224 + 1))
            A.append(X[w][:, start : start + 224])
            B.append(Y[w][:, start : start + 224])
        logit = net(torch.stack(A))
        truth = torch.stack(B)
        loss = TF.binary_cross_entropy_with_logits(
            logit[:, :, 16:-16] + offset, truth[:, :, 16:-16], pos_weight=pos
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
        opt.step()
        sched.step()
        if it in (66, 132, 198, 264, 330):
            val_p = pred(net, X[val])
            err = float(np.mean((project(val_p)[:, 0] - labels(val)[:, 2]) ** 2))
            diag.append(dict(step=it, mse=err, loss=float(loss.item())))
            if err < best:
                best = err
                win = it
                state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(state)
    valp = pred(net, X[val])
    p = pred(net, X[v])
    save(root / "scores.npz", valid_p=valp, p=p, mean=mu, scale=sd)
    torch.save(state, root / "spot.pt")
    dump(
        out,
        dict(
            train=tr,
            test=v,
            val=val,
            seed=seed,
            checks=diag,
            best=win,
            nparam=sum(q.numel() for q in net.parameters()),
            width=len(mu),
        ),
        True,
    )
    print(rep, v, win, f"{time.time() - t0:.1f}", flush=True)


def verify(v, rep, device):
    tr, val = split(v)
    root = DEST / ("seed" + str(rep)) / v
    out = read(root / "out.json")
    assert tuple(out["train"]) == tr and out["val"] == val and out["test"] == v
    assert min(out["checks"], key=lambda a: a["mse"])["step"] == out["best"]
    z = dict(np.load(root / "scores.npz"))
    net = Spot(len(z["mean"]))
    net.load_state_dict(torch.load(root / "spot.pt", weights_only=True, map_location="cpu"))
    net = net.to(device)
    errs = []
    for name, w in (("valid_p", val), ("p", v)):
        x = build(w, tr)
        a = np.clip((x - z["mean"]) / z["scale"], -5.0, 5.0)
        b = pred(net, torch.from_numpy(a.T.copy()).to(device))
        errs.append(float(np.max(abs(b - z[name]))))
    assert max(errs) < 3e-5
    return dict(test=v, seed=rep, err=errs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    configure()
    if not a.check:
        for rep in a.repeat:
            for v in VERS:
                single(v, rep, a.device)
    else:
        out = [verify(v, r, a.device) for r in a.repeat for v in VERS]
        print(len(out), max(max(q["err"]) for q in out))
        dump(DEST / "check.json", out, True)
