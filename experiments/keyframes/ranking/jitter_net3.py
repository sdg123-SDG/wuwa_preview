"""Variable-length deep set, recurrent, and local/global attention rankers on simulated chapter offsets."""

from jitter3 import *
from nets3 import Net, torch, nn, opts, fn
from datasets3 import prep
import copy

STEPS = [2, 4, 6, 9, 12, 16, 22]
SEEDS = P["seeds"] + [81769]


def offsets(lengths):
    sizes = np.array(lengths)
    return np.cumsum(sizes) - sizes


def tensors(lengths, x, y=None):
    return dict(
        x=torch.from_numpy(x),
        length=np.asarray(lengths),
        start=offsets(lengths),
        y=torch.from_numpy((y > 0).astype("f4")) if y is not None else None,
    )


def minibatch(batch, idx):
    lens = batch["length"][idx]
    T = int(lens.max())
    # Round up per minibatch. Padding mask removes tokens from all attention and loss functions.
    steps = np.arange(((T + 7) // 8) * 8)
    indices = batch["start"][idx, None] + steps[None, :]
    mask = steps[None, :] < lens[:, None]
    indices[~mask] = 0
    xx = batch["x"][indices]
    m = torch.from_numpy(mask)
    target = batch["y"][indices] * m if batch["y"] is not None else None
    return xx, m, target, indices


def neural_pred(net, data):
    net.eval()
    pred = np.zeros(len(data["x"]), dtype="f4")
    with torch.no_grad():
        order = np.argsort(data["length"], kind="stable")
        for j in range(0, len(order), 24):
            x, m, _, idx = minibatch(data, order[j : j + 24])
            ix = m.numpy()
            pred[idx[ix]] = net(x, m).numpy()[ix]
    return pred


def train_epoch(net, dat, opt, random, kind):
    net.train()
    length = dat["length"]
    n = len(length)
    ra = random.uniform(-6, 6, size=n)
    order = np.argsort(length + ra)
    batches = [order[i : i + 36] for i in range(0, n, 36)]
    random.shuffle(batches)
    for idx in batches:
        x, m, y, _ = minibatch(dat, idx)
        opt.zero_grad(set_to_none=True)
        s = net(x, m)
        z = y / y.sum(1, keepdims=True).clamp_min(1.0)
        ce = -(fn.log_softmax(s, dim=1) * z).sum(1)
        if kind == "top":
            rr = 0.5 + torch.sigmoid((s[:, None, :] - s[:, :, None]) / 0.58).sum(2)
            gain = (y * torch.sigmoid((3.5 - rr) / 0.64) / torch.log2(1 + rr)).sum(1)
            loss = 0.5 * ce - 0.5 * gain
        else:
            # Pairwise differences only for selected frames, unselected comparisons remain weak.
            i, j = torch.where(y > 0)
            neg = (y[i] == 0) & m[i]
            pp = fn.softplus(s[i] - s[i, j, None]) * neg
            val = pp.sum(1) / neg.sum(1).clamp_min(1.0) * z[i, j]
            pair = torch.zeros(len(idx), dtype=s.dtype).index_add(0, i, val)
            loss = 0.65 * ce + 0.35 * pair
        loss.mean().backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()


def train_single(cfg, dat, kind, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(**cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(STEPS), 1.0e-4)
    curves = []
    states = []
    for k in range(1, max(STEPS) + 1):
        train_epoch(net, dat["fit"], opt, rng, kind)
        schedule.step()
        if k in STEPS:
            states.append(copy.deepcopy(net.state_dict()))
            curves.append(neural_pred(net, dat["val"]))
    return states, np.stack(curves)


def prep_data(test, variant):
    tr, va = split(test)
    X, y, n, names, rec = augmented_train(tr, variant)
    vq, V, a = matrix(va, "many_dev_auto", variant == "support")
    tq, T, b = matrix(test, "many_auto", variant == "support")
    assert a == b == names
    z, mu, sd = prep(X, dict(fit=X, val=V, test=T))
    data = dict(
        fit=tensors(n, z["fit"], y),
        val=tensors([len(r["t"]) for r in vq], z["val"]),
        test=tensors([len(r["t"]) for r in tq], z["test"]),
    )
    return data, vq, tq, mu, sd, names


def worker_net(job):
    test, models = job[:2]
    opts("cpu")
    tr, va = split(test)
    location, seeds = job[2:] if len(job) > 2 else ("shift_net", SEEDS)
    start = time.monotonic()
    for v in ["plain", "support"]:
        if not any(name.startswith(v + "_") for name in models):
            continue
        dat, vq, tq, mu, sd, names = prep_data(test, v)
        metric = valfunc(va, vq)
        for name in models:
            variant, arch, kind = name.split("_")
            if variant != v:
                continue
            out = ROOT / f"models/{location}/{name}/{test}"
            out.mkdir(parents=True, exist_ok=True)
            cfg = dict(p=len(names), arch=arch, dim=48, drop=0.32)
            trials = [train_single(cfg, dat, kind, seed) for seed in seeds]
            valid = np.mean([q[1] for q in trials], 0)
            curve = [metric(scores) for scores in valid]
            win = int(np.argmax(curve))
            net = Net(**cfg)
            ans = []
            for (states, _), seed in zip(trials, seeds):
                torch.save(states[win], out / (str(seed) + ".pt"))
                net.load_state_dict(states[win])
                ans.append(neural_pred(net, dat["test"]))
            save(
                out / "scores.npz",
                test=np.mean(ans, 0),
                test_t=flat(tq),
                val=valid[win],
                val_t=flat(vq),
                mu=mu,
                sd=sd,
                names=names,
            )
            dump(
                out / "spec.json",
                dict(
                    train=tr,
                    val=va,
                    test=test,
                    config=cfg,
                    seeds=seeds,
                    steps=STEPS,
                    chosen=STEPS[win],
                    curve=curve,
                    dimension=sum(q.numel() for q in net.parameters()),
                ),
            )
            print(test, name, round(time.monotonic() - start, 1), flush=True)
    return test


def nnscore(test, name, dev=False, reload=False):
    v = split(test)[1] if dev else test
    mode = "many_dev_auto" if dev else "many_auto"
    path = ROOT / f"models/shift_net/{name}/{test}"
    spec = read(path / "spec.json")
    q = layout(v, mode)
    assert tuple(spec["train"]) == split(test)[0] and spec["val"] == split(test)[1]
    with np.load(path / "scores.npz") as z:
        field = "val" if dev else "test"
        assert np.array_equal(z[field + "_t"], flat(q))
        s = z[field]
        if reload:
            opts("cpu")
            _, x, names = matrix(v, mode, name.startswith("support_"))
            assert tuple(z["names"]) == names
            d = tensors([len(r["t"]) for r in q], np.clip((x - z["mu"]) / z["sd"], -4, 4))
            net = Net(**spec["config"])
            pred = []
            for seed in spec["seeds"]:
                net.load_state_dict(
                    torch.load(path / (str(seed) + ".pt"), map_location="cpu", weights_only=True)
                )
                pred.append(neural_pred(net, d))
            assert np.max(abs(np.mean(pred, 0) - s)) < 1e-5
    return pergroup(q, s.astype("f8"))


def compare_nets(models):
    rows = []
    overall = []
    for model in models + ["all"]:
        for orig in (0.0, 0.5, 0.75):
            items = []
            for v in VERS:
                q, y, _, _ = combine_shift(v, "plain")
                w = (
                    nnscore(v, model)
                    if model != "all"
                    else np.mean([nnscore(v, n) for n in models], 0)
                )
                z = orig * pergroup(q, y) + (1 - orig) * pergroup(q, w)
                ids = robust_orders(v, q, z, 0.5, 3)
                r = evaluate_auto(v, q, top(q, ids))
                items.append(r)
                rows.append(dict(v=v, model=model, original_weight=orig, **r))
            a = aggregate(items)
            overall.append(dict(model=model, original_weight=orig, **a))
            print(model, orig, a["recovered"], a["similar"], round(a["n3"], 4), round(a["p1"], 4))
    out = ROOT / "tables" / "shift_net"
    for suffix, points in (("overall", overall), ("per_episode", rows)):
        write_csv(out / (suffix + ".csv"), points)
    dump(out / "report.json", overall, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument(
        "models",
        nargs="*",
        default=["plain_deep_mix", "plain_pgl_top", "plain_bilstm_mix", "support_deep_mix"],
    )
    p.add_argument("--eval", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if not args.eval:
        with ProcessPoolExecutor(9) as pool:
            print(list(pool.map(worker_net, [(v, args.models) for v in VERS])))
    if not args.fit_only:
        compare_nets(args.models)
