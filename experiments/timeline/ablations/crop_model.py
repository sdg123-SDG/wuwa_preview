"""Learn style from actual detector crops without any pretraining. Isolated experiment only."""

import strict_replay
from common import *
from block_model import aligned, Basis, weights, apply_links, C
from block_graph import scaled
from block_score import summary, collect, delta, old_predictions
from formats import flags, resolve
from deep import configure
from side import match_ids
import cv2, torch
from torch import nn
from torch.nn import functional as F
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import time

cv2.setNumThreads(1)
MODE = "isolated"
DEST = ROOT / "crop" / MODE


def extract(v):
    f = DEST / "input" / (v + ".npz")
    if f.exists():
        return
    mapping = match_ids(MODE, v)
    data = dict(np.load(ROOT / "features" / MODE / (v + ".npz")))
    ids = np.array(list(mapping.values()))
    t = data["t"][ids]
    B = data["B"][ids]
    out = np.empty((len(ids), 7, 32, 96), "uint8")
    for s in np.unique(t):
        img = cv2.imread(str(DATA / f"frames/{v}/t_{s:06d}.jpg"))
        rows, cols = img.shape[:2]
        for i in np.flatnonzero(t == s):
            x0, y0, x1, y1 = B[i] * [cols, rows, cols, rows]
            w = max(2, x1 - x0)
            h = max(2, y1 - y0)
            cx = (x0 + x1) / 2
            cy = (y0 + y1) / 2

            def scale(W, H):
                a, b = int(max(0, cx - W / 2)), int(max(0, cy - H / 2))
                c, e = int(min(cols, cx + W / 2)), int(min(rows, cy + H / 2))
                z = cv2.resize(img[b:e, a:c], (96, 32), interpolation=cv2.INTER_AREA)
                return z.transpose(2, 0, 1), (a, b, c, e)

            out[i, :3], _ = scale(w + 0.22 * h, h * 1.22)
            W = max(w * 1.4, 10 * h, 0.32 * cols)
            H = max(5 * h, W * 0.45)
            out[i, 3:6], (a, b, c, e) = scale(W, H)
            X = (np.arange(96) + 0.5) * (c - a) / 96 + a
            Y = (np.arange(32) + 0.5) * (e - b) / 32 + b
            out[i, 6] = 255 * (((X >= x0) & (X < x1))[None, :] & ((Y >= y0) & (Y < y1))[:, None])
    save(f, ix=np.array(list(mapping.keys())), x=out, detected_boxes=B, t=t)


def load(d):
    items = [dict(np.load(DEST / "input" / (v + ".npz"))) for v in VERS]
    for name, trg in (("ix", "ix"), ("detected_boxes", "B"), ("t", "t")):
        assert np.allclose(np.concatenate([a[name] for a in items]), d[trg])
    return np.concatenate([a["x"] for a in items])


class Crop(nn.Module):
    def __init__(self, width, with_meta):
        super().__init__()
        self.with_meta = with_meta

        def conv(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.SiLU(),
                nn.MaxPool2d(2),
            )

        self.view = nn.Sequential(
            conv(7, 16),
            conv(16, 24),
            conv(24, 36),
            conv(36, 48),
            nn.AvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(144, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.30),
        )
        if with_meta:
            self.tab = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(width, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(0.21),
            )
            self.skip = nn.Linear(96, C)
        d = 144 if with_meta else 48
        self.fc = nn.Sequential(
            nn.Linear(d, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.18), nn.Linear(64, C)
        )

    def forward(self, x, img):
        if self.training:
            r = torch.rand((img.shape[0], 1, 1, 1), device=img.device)
            a = torch.rand((img.shape[0], 3, 1, 1), device=img.device) - 0.5
            pix = (img[:, :6] * (0.8 + 0.4 * r) + 0.42 * a.repeat(1, 2, 1, 1)).clamp(-1.8, 1.8)
            img = torch.cat((pix, img[:, 6:]), dim=1)
        z = self.view(img)
        if not self.with_meta:
            return self.fc(z)
        t = self.tab(x)
        return self.fc(torch.cat([t, z], 1)) + self.skip(t)


def fit(v, data, images, check=False, device="cuda"):
    dest = DEST / (v + ".npz")
    if dest.exists() and not check:
        return
    d = data
    tr, val = split(v)
    a = np.flatnonzero(np.isin(d["v"], tr) & (d["src"] != "bulk"))
    q = np.flatnonzero(np.isin(d["v"], (v, val)))
    basis = Basis(d, a)
    basis.scale.pop("img")
    x = torch.from_numpy(scaled(basis, d)).to(device)
    labs = torch.tensor(d["y"], dtype=torch.long, device=device)
    weight = torch.zeros(len(labs), device=device)
    weight[a] = torch.tensor(weights(d, a, 0.5, 0.0), dtype=torch.float32, device=device)
    seen = torch.bincount(labs[a], minlength=C) > 0
    train = torch.tensor(a, dtype=torch.long, device=device)
    query = torch.tensor(q, dtype=torch.long, device=device)
    tag, cl = flags(d)
    out = {}
    params = {}
    elapsed = time.time()
    for typ, flag in (("crop", False), ("both", True)):
        torch.manual_seed(SEED + 3000 + int(v[-1]))
        model = Crop(x.shape[-1], flag).to(device)
        params[typ] = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.0026, weight_decay=0.02, foreach=False, fused=True
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 32, eta_min=0.0002)

        def logits(ids):
            return model(x[ids], images[ids]).masked_fill(~seen[None, :], -1.0e4)

        held = []
        ck = DEST / "state" / v
        ck.mkdir(parents=True, exist_ok=True)
        for ep in range(32):
            if not check:
                model.train()
                for ids in train[torch.randperm(len(train), device=device)].split(96):
                    z = logits(ids)
                    loss = (
                        F.cross_entropy(z, labs[ids], reduction="none") * weight[ids]
                    ).sum() / weight[ids].sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0, foreach=False)
                    opt.step()
                sched.step()
            if ep in (11, 21, 31):
                dst = ck / (typ + str(ep) + ".pt")
                if check:
                    model.load_state_dict(torch.load(dst, weights_only=True, map_location=device))
                else:
                    torch.save({k: z.cpu() for k, z in model.state_dict().items()}, dst)
                model.eval()
                with torch.inference_mode():
                    held.append(
                        torch.cat([logits(ids).softmax(1) for ids in query.split(96)]).cpu().numpy()
                    )
        out[typ] = np.mean(held, 0)
        out[typ + "_rules"] = resolve(apply_links(out[typ], d["links"][q]), tag[q], cl[q], "counts")
    g = np.load(ROOT / "graph" / MODE / (v + ".npz"))
    assert np.array_equal(q, g["q"])
    out["ref"] = g["mixed"]
    out["low_cnn"] = 0.80 * out["ref"] + 0.20 * out["both_rules"]
    out["combined"] = 0.55 * out["ref"] + 0.45 * out["both_rules"]
    out["style"] = 0.85 * out["ref"] + 0.15 * out["crop_rules"]
    if check:
        z = np.load(dest)
        assert tuple(z["train"]) == tr and np.array_equal(z["q"], q)
        return max(float(np.max(abs(z[k] - u))) for k, u in out.items())
    save(dest, q=q, train=tr, val=val, **out)
    dump(DEST / (v + ".json"), dict(train=tr, val=val, params=params), True)
    print(v, params, "sec", round(time.time() - elapsed, 1), flush=True)


def run():
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(extract, VERS))
    configure()
    data = aligned(MODE)
    imgs = load(data)
    x = torch.from_numpy(imgs).to("cuda", dtype=torch.float32) / 85.0 - 1.5
    for v in VERS:
        fit(v, data, x)
    g = gold()
    held, choices = collect("crop", MODE, include_links=False)
    metrics = {k: summary(g, p) for k, p in held.items()}
    baseline = read(ROOT / "diagnostics/blocks.json")["methods"]["ensemble"]["end"]
    assert np.isclose(metrics["ref"]["end"], baseline)
    dump(DEST / "scores.json", metrics, True)
    dump(DEST / "choices.json", choices, True)
    dump(DEST / "deltas.json", {k: delta(g, held["ref"], p) for k, p in held.items()}, True)
    save(DEST / "heldout.npz", **held)
    for name, s in metrics.items():
        print(name, round(s["end"], 5), s["correct"], flush=True)
    checks = {v: fit(v, data, x, True) for v in VERS}
    assert max(checks.values()) < 0.0001
    dump(DEST / "check.json", checks)


if __name__ == "__main__":
    run()
