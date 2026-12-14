"""Three seeds of the existing small ASRF, fitted only on previous releases. No per-target tuning."""

from chron_roles3 import *
from deep import configure, targets, forward, make_net, criterion, topic_score
import torch, copy, time
import order


def fit(job):
    te, repeat = job
    tr, val = windows(te)
    path = WORK / te
    s = read(path / "input_spec.json")
    assert (tuple(s["train"]), s["val"], s["test"]) == (tr, val, te)
    assert s["plan"] == sha(ROOT / "prospective_plan.json")
    seed = SEED + VERS.index(te) + repeat * 100
    steps = PLAN["steps"]
    rng = np.random.default_rng(seed)
    configure()
    torch.manual_seed(seed)
    now = time.monotonic()
    y = {}
    b = {}
    xs = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for v in (*tr, val, te):
            with np.load(path / f"input_{v}.npz") as z:
                xs[v] = torch.from_numpy(z["x"])
            if v in tr:
                r, a = targets(v, "asrf")
                y[v] = torch.as_tensor(r)
                b[v] = torch.as_tensor(a)
        cnt = np.bincount(torch.cat(list(y.values())).numpy(), minlength=len(TOPICS))
        w = torch.as_tensor((np.median(cnt) / cnt.clip(1)) ** 0.45, dtype=torch.float32)
        r = float(torch.cat(list(b.values())).mean().item())
        pos = torch.tensor((1 - r) / r, dtype=torch.float32)
        net = make_net(s["dim"], "asrf")
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.0015, weight_decay=0.01, foreach=False, fused=False
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
        stamps = set(np.round(np.linspace(steps * 0.25, steps, 5)).astype(int))
        trace = []
        best = -1
        length = 448
        for step in range(1, steps + 1):
            net.train()
            inputs = []
            labs = []
            edges = []
            for v in rng.choice(tr, size=5):
                st = int(
                    np.clip(
                        rng.integers(-length // 2, len(y[v]) - length // 2 + 1),
                        0,
                        len(y[v]) - length,
                    )
                )
                sl = slice(st, st + length)
                inputs.append(xs[v][:, sl])
                labs.append(y[v][sl])
                edges.append(b[v][sl])
            x = torch.nn.functional.dropout1d(torch.stack(inputs), p=0.21, training=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(net(x), torch.stack(labs), torch.stack(edges), w, pos, "asrf")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, foreach=False)
            opt.step()
            sched.step()
            if step in stamps:
                assert torch.isfinite(loss)
                p, _ = forward(net, xs[val])
                f = topic_score(val, p.argmax(1))["F"]
                trace.append(dict(step=step, score=f))
                if f > best:
                    state = copy.deepcopy(net.state_dict())
                    idx = step
                    best = f
        net.load_state_dict(state)
        vp, vb = forward(net, xs[val])
        p, c = forward(net, xs[te])
        name = "asrf_" + str(repeat)
        torch.save(state, path / (name + ".pt"))
        save(path / (name + ".npz"), val=vp, val_boundary=vb, p=p, boundary=c)
        dump(
            path / (name + ".json"),
            dict(
                seed=seed,
                train=tr,
                val=val,
                test=te,
                checks=trace,
                best=idx,
                params=sum(x.numel() for x in net.parameters()),
            ),
            True,
        )
    print(te, repeat, idx, round(time.monotonic() - now, 2), flush=True)


def decode(te):
    tr, val = windows(te)
    path = WORK / te
    priors = order.learn(tr)
    save(path / "ordering.npz", **priors)
    probs = []
    tst = []
    for repeat in PLAN["seeds"]:
        with np.load(path / f"asrf_{repeat}.npz") as z:
            probs.append(z["val"])
            tst.append(z["p"])
    vp = np.mean(probs, 0)
    p = np.mean(tst, 0)
    with np.load(path / f"bound_{val}.npz") as z:
        vc = z["cuts"]
    with np.load(path / f"bound_{te}.npz") as z:
        cuts = z["cuts"]
    opts = {
        k: topic_score(val, order.infer(vp, vc, priors, k))["F"]
        for k in [*order.METHODS, "stable_start"]
    }
    best = max(opts, key=opts.get)
    topic = order.infer(p, cuts, priors, best)
    save(path / "episodes.npz", test=te, p=p, cuts=cuts, topic=topic)
    edges = np.r_[0, cuts, len(topic)]
    q = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        assert np.all(topic[a:b] == topic[a])
        q.append(dict(v=te, j=i, start=int(a), end=int(b), topic=TOPICS[topic[a]]))
    dump(path / "chapters.json", q, True)
    dump(
        path / "topic_spec.json",
        dict(train=tr, val=val, test=te, valid=opts, best=best, n=len(q)),
        True,
    )
    print(te, best, len(q), flush=True)


if __name__ == "__main__":
    if "--decode" not in sys.argv:
        with ProcessPoolExecutor(10) as pool:
            list(pool.map(fit, [(v, i) for v in PLAN["targets"] for i in PLAN["seeds"]]))
    for v in PLAN["targets"]:
        decode(v)
