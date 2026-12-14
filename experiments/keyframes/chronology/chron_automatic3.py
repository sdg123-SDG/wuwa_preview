"""Forward-only, blind to the held-out manual chapters, keyframes and other upstream fits."""

from chron_roles3 import *
from datasets3 import select, Group
from jitter3 import KEYS
from phases3 import candidates, regenerate
from extra3 import worker
from features3 import static
from nets3 import Net, opts, predict, torch
from forest3 import SEEDS
from combine3 import pergroup
from supported3 import robust_orders
from deployed3 import top, valid_choices
import lightgbm as lgb

MODES = ("auto", "phase5", "phase10", "shift-3", "shift3")
TAG = "chron_"
METHODS = ["vision", "text", "care", "set", "combined"]


def guard(event, args):
    if event != "open" or not isinstance(args[0], (str, bytes)):
        return
    file = str(args[0])
    assert not any(
        x in file
        for x in (
            "/data/annotations/keyframes/",
            "/data/annotations/topics/",
            "/data/datasets/",
            "/data/experiments/",
            "/reference/",
            "/history/",
            "/layout/ref/",
            "/layout/auto/",
            "/transfer/",
            "/deliver/",
            "/verification/",
            "/pred/",
            "/scores/",
            "/tables/",
            "/cross/",
        )
    ), file


def generate(te):
    h = phraw(te)
    n = dur(te)
    init = read(WORK / te / "chapters.json")
    root = ROOT / "layout"
    assert init[0]["start"] == 0 and init[-1]["end"] == n and n == len(h)
    rows = []
    for i, r in enumerate(init):
        assert (i == 0 or r["start"] == init[i - 1]["end"]) and r["j"] == i
        frames = candidates(r["start"], r["end"], n, h)
        assert 0 < len(frames) <= 36
        rows.append(dict(r, t=[s for s, k in frames], cut=[int(k == "切") for s, k in frames]))
    dump(root / (TAG + "auto") / (te + ".json"), rows)
    for mode in MODES[1:]:
        regenerate(te, mode, TAG)
    for mode in MODES:
        static(te, TAG + mode)
    worker((te, [TAG + m for m in MODES], False))


def collect(v, mode):
    q = layout(v, mode)
    z = {}
    for part in ("features", "extra"):
        with np.load(ROOT / f"{part}/{mode}/{v}.npz") as f:
            assert np.array_equal(flat(q), f["t"])
            z.update({k: f[k] for k in f.files if k != "t"})
    x = {k: select(z, k)[0] for k in ["vision", "text"]}
    x["care"] = np.column_stack([z[k][:, idx] for k, idx in KEYS.items()])
    return q, x


def modelbank(te, refit):
    tr, val = windows(te)
    root = ROOT / "forward" / te
    a = read(root / "config.json")
    assert tuple(a["train"]) == tr and a["valid"] == val and a["test"] == te
    if refit:
        root = ROOT / "forward_refit" / te
        assert tuple(read(root / "trained.json")["train"]) == (*tr, val)
    trees = {
        key: [lgb.Booster(model_file=str(root / f"{key}_{s}.txt")) for s in SEEDS]
        for key in ("vision", "text", "care")
    }
    nets = []
    for s in SEEDS[:3]:
        net = Net(**a["parameters"]["set"]["config"])
        net.load_state_dict(torch.load(root / f"set_{s}.pt", map_location="cpu", weights_only=True))
        nets.append(net.eval())
    with np.load(root / "normalization.npz") as f:
        st = f["mu"], f["sd"]
    return trees, nets, st


def apply_bank(te, q, x, bank):
    trees, nets, (mu, sd) = bank
    scored = {
        k: np.mean([m.predict(x[k], raw_score=True, num_threads=1) for m in group], 0)
        for k, group in trees.items()
    }
    group = Group((te,), q, {})
    u = ((x["care"] - mu) / sd).clip(-4, 4).astype("f4")
    pad = group.pad(u, 0.0)
    mask = np.arange(pad.shape[1])[None, :] < group.lengths[:, None]
    z = torch.as_tensor(pad), torch.as_tensor(mask)
    scored["set"] = np.mean([predict(net, z) for net in nets], 0)
    scored["combined"] = np.mean([pergroup(q, scored[k]) for k in ("care", "set")], 0)
    return scored


def merge(predictions, key):
    q = []
    s = []
    single = len(predictions) == 1
    normalized = [
        [(r, vec[sl]) for r, sl in slices(rows)]
        for rows, sc in predictions
        for vec in [pergroup(rows, sc[key])]
    ]
    for group in zip(*normalized, strict=True):
        ref = group[0][0]
        times = defaultdict(list)
        u = {}
        for row, scores in group:
            assert (row["start"], row["end"]) == (ref["start"], ref["end"])
            for t, a, k in zip(row["t"], scores, row["cut"], strict=True):
                times[t].append(a)
                u[t] = k
        tt = sorted(times)
        q.append(dict(ref, t=tt, cut=[u[t] for t in tt]))
        s.extend([np.mean(times[t]) - 0.5 * (1 - len(times[t]) / len(group)) for t in tt])
    return q, np.array(s)


def rank(te, regenerate_data=True):
    opts("cpu")
    where = WORK / te / "ranking"
    if regenerate_data:
        generate(te)
    arrays = [collect(te, TAG + m) for m in MODES]
    out = {}
    for refit in (False, True):
        tag = "refit" if refit else "before"
        bank = modelbank(te, refit)
        predictions = [(q, apply_bank(te, q, x, bank)) for q, x in arrays]
        for kind, num in (("one", 1), ("five", 5)):
            pack = {}
            frozen = None
            for key in METHODS:
                rows, s = merge(predictions[:num], key)
                if frozen is None:
                    frozen = rows
                else:
                    assert rows == frozen
                chosen = top(rows, robust_orders(te, rows, s, 0.5, 3))
                valid_choices(rows, chosen)
                pack[key] = s
                out[f"{tag}_{kind}_{key}"] = chosen
            dump(where / f"{kind}.json", rows)
            save(where / f"{tag}_{kind}.npz", t=flat(rows), **pack)
    dump(where / "selected.json", out)
    print(te, len(out), len(rows), len(flat(rows)), flush=True)


def job(te):
    sys.addaudithook(guard)
    with threadpool_limits(limits=1):
        rank(te)


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(job, PLAN["targets"]))
