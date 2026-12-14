"""Independent seed sensitivity of the selected compact deployment algorithm. Tests are not used to pick a seed."""

from jitter_net3 import *


def inputs(v, tag):
    y = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[tag]
    original = tag == "original"
    base = ROOT / "models"
    if original:
        bag = "bag/binary_gist"
        first = "bag_members/binary_gist_" + str(y[0])
    else:
        prefix = "repeat_" + tag
        bag = prefix + "/bag"
        first = prefix + "/first"
        base = base / prefix
    p = base / "shift_net/plain_pgl_top" / v
    q, X, names = matrix(v, "many_auto", False)
    spec = read(p / "spec.json")
    assert spec["seeds"] == y[:3] and tuple(spec["train"]) == split(v)[0]
    with np.load(p / "scores.npz") as z:
        assert np.array_equal(flat(q), z["test_t"]) and names == tuple(z["names"])
        d = tensors([len(r["t"]) for r in q], np.clip((X - z["mu"]) / z["sd"], -4, 4))
        net = Net(**spec["config"])
        net.load_state_dict(
            torch.load(p / (str(y[0]) + ".pt"), weights_only=True, map_location="cpu")
        )
        one_nn = neural_pred(net, d)
        avg_nn = z["test"]
    path = base / "jitter/plain" / v
    meta = read(path / "fit.json")
    assert [a["seed"] for a in meta["grid"]] == y[:2] * 2
    with np.load(path / "scores.npz") as z:
        assert np.array_equal(flat(q), z["test_t"])
        stems = np.stack([pergroup(q, s.astype("f8")) for s in z["test"]])
        mid = stems.mean(0)
        single = stems[[0, 2]].mean(0)
    q0, raw = merge(v, bag, TRIALS["extended"][0], 0.5)
    q1, minimum = merge(v, first, TRIALS["extended"][0], 0.5)
    assert np.array_equal(flat(q0), flat(q)) and np.array_equal(flat(q1), flat(q))
    normal = lambda a: pergroup(q, a.astype("f8"))
    result = dict(
        full=0.5 * normal(raw) + 0.25 * normal(mid) + 0.25 * normal(avg_nn),
        small=0.5 * normal(minimum) + 0.25 * normal(single) + 0.25 * normal(one_nn),
        budget=0.5 * normal(raw) + 0.25 * normal(mid) + 0.25 * normal(one_nn),
        trees=0.5 * normal(raw) + 0.5 * normal(mid),
    )
    if original:
        ref = np.load(ROOT / f"scores/paired_eval/auto/{v}/test.npz")["compact"]
        assert np.max(abs(result["full"] - ref)) < 1.0e-5
    return q, result


def worker_compare(v):
    opts("cpu")
    rows = []
    for tag in ("original", "B", "C", "D", "E"):
        q, variants = inputs(v, tag)
        for size, s in variants.items():
            choices = top(q, robust_orders(v, q, s, 0.5, 3))
            r = evaluate_auto(v, q, choices)
            rows.append(dict(v=v, tag=tag, size=size, **r))
        save(ROOT / f"verification/seed/{tag}/{v}.npz", t=flat(q), **variants)
    return rows


def summarize_seed(rows):
    stats = []
    for tag in ("original", "B", "C", "D", "E"):
        for size in ("full", "trees", "budget", "small"):
            r = aggregate(
                [
                    {k: v for k, v in x.items() if k not in ("v", "tag", "size")}
                    for x in rows
                    if (x["tag"], x["size"]) == (tag, size)
                ]
            )
            stats.append(dict(tag=tag, size=size, **r))
            print(tag, size, round(r["n3"], 4), r["recovered"], r["similar"], round(r["hit"], 3))
    dr = ROOT / "tables/seed"
    write_csv(dr / "per_episode.csv", rows)
    write_csv(dr / "overall.csv", stats)
    dump(dr / "report.json", stats, True)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        parts = list(pool.map(worker_compare, VERS))
    summarize_seed(sum(parts, []))
