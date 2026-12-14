"""Small independent temporal classifiers. Optional training-only episode-excluded soft targets."""

import strict_replay
from common import *
from episode_score import *
from sequence_net import Residual
import torch
from torch import nn
from torch.nn import functional as F
from deep import configure, targets, forward
from series import views, create, apply
import time, copy, argparse

ROOTS = ROOT / "slim"
MODES = ("direct", "distill")


class Student(nn.Module):
    def __init__(self, n, d=48):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv1d(n, d, 1), nn.GELU(), nn.Dropout(0.15))
        self.trunk = nn.Sequential(*[Residual(d, r) for r in (1, 2, 4, 8, 16, 32)])
        self.last = nn.LayerNorm(d)
        self.topic = nn.Conv1d(d, 13, 1)
        self.point = nn.Sequential(
            nn.Conv1d(2 * d, 24, 3, padding=1), nn.SiLU(), nn.Dropout(0.15), nn.Conv1d(24, 1, 1)
        )

    def forward(self, x):
        h = self.entry(x)
        y = self.last(self.trunk(h).transpose(1, 2)).transpose(1, 2)
        return [self.topic(y)], [self.point(torch.cat([h, y], 1))]


def make(test):
    tr, val = split(test)
    xs, stat, slices = create("isolated", "counts", test, "clean")
    used = stat["std"] > 0.00101
    l, r = slices["image"]
    assert not np.any(used[l:r])
    cols = np.where(used)[0]
    stat = {k: a[used] for k, a in stat.items()}
    return {v: apply(x[:, used], stat) for v, x in xs.items()}, stat, cols, slices


def fit(test, method, repeat):
    root = ROOTS / (method + "_" + str(repeat)) / test
    if (root / "out.json").exists():
        return
    t0 = time.time()
    tr, val = split(test)
    seed = SEED + repeat * 100 + int(test[-1]) + 23000
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    a, stat, cols, slices = make(test)
    x = {v: torch.from_numpy(z).cuda() for v, z in a.items()}
    del a
    teach = method == "distill"
    y = {}
    b = {}
    probs = {}
    orig = {}
    for v in tr:
        prob, near = targets(v, "tcn")
        y[v] = torch.from_numpy(prob).long().cuda()
        b[v] = torch.from_numpy(near).cuda()
        if teach:
            from branch import proba

            p = proba("isolated", v, tr, "plain")
            orig[v] = [a for a in tr if a != v]
            assert np.allclose(p.sum(1), 1.0, atol=1e-5) and not set(orig[v]) & {test, val, v}
            probs[v] = torch.from_numpy(p).cuda()
    assert not teach or (len(probs) == 7 and not ({val, test} & set(probs)))
    c = torch.bincount(torch.cat(list(y.values())), minlength=NUM).float()
    weight = (c.median() / c.clamp(min=1)) ** 0.45
    ratio = torch.cat(list(b.values())).mean()
    pos = (1 - ratio) / ratio
    net = Student(len(cols)).cuda()
    params = sum(p.numel() for p in net.parameters())
    assert params <= 100000
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.015, foreach=False, fused=True
    )
    steps = 320
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00016)
    trace = []
    win = -1
    for it in range(1, steps + 1):
        net.train()
        A = []
        Y = []
        B = []
        Q = []
        for v in rng.choice(tr, 5):
            start = int(np.clip(rng.integers(-224, len(y[v]) - 223), 0, len(y[v]) - 448))
            s = slice(start, start + 448)
            A.append(x[v][:, s])
            Y.append(y[v][s])
            B.append(b[v][s])
            if teach:
                Q.append(probs[v][s])
        yy = torch.stack(Y)
        bb = torch.stack(B)
        z, h = net(F.dropout1d(torch.stack(A), p=0.21, training=True))
        log = z[-1].log_softmax(1)
        true = -log.gather(1, yy[:, None, :])[:, 0]
        if teach:
            true = 0.78 * true - 0.22 * (torch.stack(Q) * log.transpose(1, 2)).sum(-1)
        loss = (true * weight[yy]).sum() / weight[yy].sum()
        delta = (log[:, :, 1:] - log[:, :, :-1].detach()).clamp(-4.0, 4.0).square().mean(1)
        loss = (
            loss
            + 0.12 * (delta * (1.0 - bb[:, 1:])).mean()
            + 0.36 * F.binary_cross_entropy_with_logits(h[-1][:, 0], bb, pos_weight=pos)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
        opt.step()
        sched.step()
        if it in (80, 140, 200, 260, 320):
            pv, sv = forward(net, x[val])
            f = topic_score(val, pv.argmax(1))["F"]
            trace.append(dict(step=it, val=f, loss=float(loss.item())))
            if f > win:
                win = f
                step = it
                state = copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    pv, sv = forward(net, x[val])
    p, s = forward(net, x[test])
    save(root / "scores.npz", p=p, valid_p=pv, pred=s, valid_raw=sv)
    save(root / "scale.npz", index=cols, **stat)
    torch.save({k: q.cpu() for k, q in state.items()}, root / "model.pt")
    raw = topic_score(test, p.argmax(1))
    dump(
        root / "out.json",
        dict(
            train=tr,
            val=val,
            test=test,
            teacher=orig,
            seed=seed,
            method=method,
            slices=slices,
            width=len(cols),
            best=step,
            trace=trace,
            parameters=params,
            raw=raw,
            elapsed=time.time() - t0,
        ),
        True,
    )
    print(
        method,
        repeat,
        test,
        params,
        step,
        round(raw["F"], 4),
        round(time.time() - t0, 1),
        flush=True,
    )


def scores(name, test, valid=False, device="cpu"):
    # No reference labels or kernel input used in the classifier forward pass.
    path = ROOTS / name / test
    cfg = read(path / "out.json")
    tr, val = split(test)
    assert tuple(cfg["train"]) == tr and cfg["val"] == val
    assert cfg["best"] == max(cfg["trace"], key=lambda z: z["val"])["step"]
    stat = dict(np.load(path / "scale.npz"))
    cols = stat.pop("index")
    v = val if valid else test
    d = views("isolated", "counts", test, v, "clean")
    arr = apply(np.column_stack(list(d.values()))[:, cols], stat)
    model = Student(len(cols))
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return forward(model.to(device), torch.from_numpy(arr).to(device))


def check():
    def deny_kernel(event, args):
        if event == "open" and "/branch/" in str(args[0]):
            raise RuntimeError("Unexpected use of the teacher during inference")

    sys.addaudithook(deny_kernel)
    results = []
    for path in sorted(ROOTS.glob("*_?")):
        if not path.is_dir():
            continue
        for v in VERS:
            c = read(path / v / "out.json")
            checks = {}
            y = dict(np.load(path / v / "scores.npz"))
            for target in ("cuda", "cpu"):
                errs = []
                for flag in (False, True):
                    p, s = scores(path.name, v, flag, target)
                    errs += [
                        float(np.max(abs(p - y["valid_p" if flag else "p"]))),
                        float(np.max(abs(s - y["valid_raw" if flag else "pred"]))),
                    ]
                checks[target] = max(errs)
            assert checks["cuda"] < 3.0e-5 and checks["cpu"] < 0.02, checks
            results.append(dict(name=path.name, v=v, errors=checks, params=c["parameters"]))
    assert len(results) == 54
    print(len(results), {k: max(r["errors"][k] for r in results) for k in ("cuda", "cpu")})
    dump(ROOTS / "checks.json", results, True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repeat", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    configure()
    if args.check:
        check()
    else:
        for repeat in args.repeat:
            for method in MODES:
                for v in VERS:
                    fit(v, method, repeat)
