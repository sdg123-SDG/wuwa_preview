"""Evaluate candidate support from independent extraction schedules, with fixed mild MMR."""

from union3 import *
from diversity3 import decode, ham, order_one
from concurrent.futures import ProcessPoolExecutor


def robust_orders(v, q, s, mmr=0.5, bounds=0):
    if not bounds:
        return decode(v, q, s, ("mmr", mmr))
    out = {}
    for r, k in slices(q):
        t = np.array(r["t"])
        dist = ham(h(v)[t])
        z = s[k]
        base = (z - z.mean()) / max(z.std(), 1e-5)
        taken = []
        num = min(3, len(t))
        tempor = np.abs(t[:, None] - t[None, :])
        for _ in range(num):
            crit = base.copy()
            if taken:
                d = dist[:, taken].min(1)
                crit -= mmr * np.maximum(0, 1 - d.astype("f8") / 19.0)
                # Two candidates from different sampling schedules at adjacent timestamps can be the same picture.
                repeat = ((dist[:, taken] < 10) & (tempor[:, taken] <= bounds)).any(1)
                proposed = ~repeat
                proposed[taken] = False
                if proposed.any():
                    crit[repeat] = -np.inf
            crit[taken] = -np.inf
            taken.append(int(np.argmax(crit)))
        out[r["j"]] = taken
    return out


TRIALS = {
    "original": ([A], 0.0, 0),
    "round5": ([F], 0.0, 0),
    "round10": ([T], 0.0, 0),
    "offset": ([A, L, R], 0.5, 0),
    "offset_nms": ([A, L, R], 0.5, 3),
    "merged": ([A, T], 0.5, 0),
    "merged_nms": ([A, T], 0.5, 3),
    "combined": ([A, F, T], 0.5, 0),
    "combined_nms": ([A, F, T], 0.5, 3),
    "combined_backed": ([A, F, T], 1.0, 3),
    "extended": ([A, F, T, L, R], 0.5, 3),
    "extended_backed": ([A, F, T, L, R], 1.0, 3),
    "shift": ([A, L, R], 1.0, 3),
}


def pick_auto(v, model, trial, mmr=0.5):
    modes, penalty, bounds = TRIALS[trial]
    q, y = merge(v, model, modes, penalty)
    o = robust_orders(v, q, y, mmr, bounds)
    return q, y, o, top(q, o)


def one(job):
    v, model = job
    results = []
    for trial in TRIALS:
        q, s, o, t = pick_auto(v, model, trial)
        r = evaluate_auto(v, q, t)
        results.append(r)
    return results


def run_supported(models):
    allrows = []
    ep = []
    with ProcessPoolExecutor(9) as pool:
        for m in models:
            res = list(pool.map(one, [(v, m) for v in VERS]))
            for j, n in enumerate(TRIALS):
                r = aggregate([row[j] for row in res])
                allrows.append(dict(model=m, trial=n, **r))
                for v, items in zip(VERS, res):
                    ep.append(dict(v=v, model=m, trial=n, **items[j]))
                print(
                    m,
                    n,
                    r["reachable"],
                    r["recovered"],
                    r["similar"],
                    round(r["n3"], 4),
                    round(r["distinct"], 3),
                )
    out = ROOT / "tables" / "supported"
    write_csv(out / "per_episode.csv", ep)
    write_csv(out / "overall.csv", allrows)
    dump(out / "report.json", allrows, True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument(
        "models", nargs="*", default=["fixed", "second/pair", "second/trees", "second/plus"]
    )
    run_supported(p.parse_args().models)
