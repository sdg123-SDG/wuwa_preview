"""Train a single nine-fold run. Select weights by validation topic F1, peak rules by validation boundary F1."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, time, copy
import torch
from sequence_net import make_net, criterion
from series import views, create, apply
from episode_score import *
from scipy.ndimage import distance_transform_edt


def configure():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def path_for(mode, family, setting, kind, seed):
    return ROOT / "deep" / (mode + "_" + family) / (setting + "_" + kind + "_" + str(seed))


def targets(v, kind):
    y, b = annotations(v)
    flags = np.zeros(len(y), bool)
    flags[b] = True
    proximity = (
        np.exp(-0.5 * (distance_transform_edt(~flags) / 4.5) ** 2) if kind != "asrfhard" else flags
    )
    return y, proximity.astype("f4")


@torch.inference_mode()
def forward(net, x):
    net.eval()
    cc, bb = net(x[None])
    q = cc[-1][0].softmax(0).T.cpu().numpy()
    s = bb[-1][0, 0].sigmoid().cpu().numpy()
    return q, s


def fit_one(test, mode, family, setting, kind, repeat, device, steps=320):
    seed = SEED + VERS.index(test) + repeat * 100
    t0 = time.time()
    root = path_for(mode, family, setting, kind, repeat) / test
    file = root / "out.json"
    if file.exists():
        assert read(file)["steps"] == steps
        return read(file)["metrics"]
    root.mkdir(parents=True, exist_ok=True)
    train, val = split(test)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    xs, stat, slices = create(mode, family, test, setting)
    inputs = {v: torch.from_numpy(apply(x, stat)).to(device) for v, x in xs.items()}
    del xs
    y = {}
    b = {}
    for v in VERS:
        z, r = targets(v, kind)
        y[v] = torch.as_tensor(z, device=device)
        b[v] = torch.as_tensor(r, device=device)
    counts = np.bincount(np.concatenate([targets(v, kind)[0] for v in train]), minlength=NUM)
    weights = torch.tensor(
        (np.median(counts) / counts.clip(1)) ** 0.45, dtype=torch.float32, device=device
    )
    ratio = float(torch.cat([b[v] for v in train]).mean().item())
    pos = torch.tensor((1.0 - ratio) / ratio, dtype=torch.float32, device=device)
    net = make_net(len(stat["mean"]), kind).to(device)
    params = sum(p.numel() for p in net.parameters())
    lr = 0.0015 if kind.startswith("asrf") else 0.0022
    opt = torch.optim.AdamW(
        net.parameters(), lr=lr, weight_decay=0.01, foreach=False, fused=device.startswith("cuda")
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    best = -1
    trace = []
    batch = 5
    length = 448
    checks = set(np.round(np.linspace(steps * 0.25, steps, 5)).astype(int))
    for step in range(1, steps + 1):
        net.train()
        chunks = []
        labels = []
        bound = []
        for v in rng.choice(train, size=batch):
            start = int(
                np.clip(
                    rng.integers(-length // 2, len(y[v]) - length // 2 + 1), 0, len(y[v]) - length
                )
            )
            sl = slice(start, start + length)
            chunks.append(inputs[v][:, sl])
            labels.append(y[v][sl])
            bound.append(b[v][sl])
        x = torch.stack(chunks)
        a = torch.stack(labels)
        g = torch.stack(bound)
        x = torch.nn.functional.dropout1d(x, p=0.21, training=True)
        opt.zero_grad(set_to_none=True)
        loss = criterion(net(x), a, g, weights, pos, kind)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
        opt.step()
        sched.step()
        if step in checks:
            assert torch.isfinite(loss).item()
            p, s = forward(net, inputs[val])
            f = topic_score(val, p.argmax(1))["F"]
            trace.append(dict(step=step, val=f, loss=float(loss.item())))
            if f > best:
                best = f
                state = copy.deepcopy(net.state_dict())
                best_step = step
    net.load_state_dict(state)
    vp, vs = forward(net, inputs[val])
    p, score = forward(net, inputs[test])
    std = 1.25 if kind != "asrfhard" else 0.7
    vs_smooth = gaussian_filter1d(vs, std)
    rule = validate_rule(val, vs_smooth)
    m, array = evaluate(test, gaussian_filter1d(score, std), rule, p)
    save(root / "scale.npz", **stat)
    save(root / "scores.npz", validation=vs_smooth, valid_p=vp, valid_raw=vs, pred=score, **array)
    torch.save({k: v.cpu() for k, v in state.items()}, root / "model.pt")
    result = dict(
        mode=mode,
        family=family,
        setting=setting,
        kind=kind,
        test=test,
        train=train,
        val=val,
        steps=steps,
        trace=trace,
        seed=seed,
        best=best_step,
        parameters=params,
        slices=slices,
        std=std,
        metrics=m,
        sec=time.time() - t0,
    )
    dump(file, result, True)
    print(
        kind,
        setting,
        test,
        "step",
        best_step,
        "macro",
        round(m["topic"]["F"], 3),
        "S10",
        round(m["equal"]["S10"], 3),
        "sec",
        round(time.time() - t0, 1),
        flush=True,
    )
    return m


def replay(root, device):
    a = read(root / "out.json")
    v = a["test"]
    assert tuple(a["train"]) == split(v)[0]
    d = views(a["mode"], a["family"], v, v, a["setting"])
    stat = dict(np.load(root / "scale.npz"))
    x = torch.from_numpy(apply(np.column_stack(list(d.values())), stat)).to(device)
    model = make_net(x.shape[0], a["kind"])
    model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
    p, s = forward(model.to(device), x)
    with np.load(root / "scores.npz") as z:
        return np.max(abs(z["p"] - p)).item(), np.max(abs(z["pred"] - s)).item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode")
    ap.add_argument("family")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeat", type=int, default=0)
    ap.add_argument("--steps", type=int, default=320)
    a = ap.parse_args()
    configure()
    for r in a.runs:
        setting, kind = r.split(":")
        summary_rows = {
            v: fit_one(v, a.mode, a.family, setting, kind, a.repeat, a.device, a.steps)
            for v in VERS
        }
        finish(path_for(a.mode, a.family, setting, kind, a.repeat), summary_rows)
