"""Six feature sets compared on identical folds. Match layers, learning rates and seeds within each architecture."""

from nets3 import *
from trees3 import tree
from forest3 import SEEDS
from deployed3 import *
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor

LAYERS = ("position", "pixels", "ocr", "roles", "topics", "all")
VIS = set("position visual motion quality sound represent vrel recur comp".split())
ROLES = set("role rprofile rcontext rdelta".split())
TOP = {"topic"}
DEST = ROOT / "tables/controlled"


def sub(g, xx, names, layer):
    incl = lambda k: {
        "position": k == "position",
        "pixels": k in VIS,
        "ocr": k not in ROLES | TOP,
        "roles": k not in TOP,
        "topics": k not in ROLES,
        "all": True,
    }[layer]
    idx = [j for j, v in enumerate(names) if incl(v.split("_")[0])]
    assert len(idx) > 0
    return {k: np.ascontiguousarray(v[:, idx]) for k, v in xx.items()}, tuple(names[i] for i in idx)


def work(v):
    g = fold(v)
    opts("cpu")
    st = time.monotonic()
    with threadpool_limits(limits=1):
        full = {k: a.matrix("gist")[0] for k, a in g.items()}
        names = g["fit"].matrix("gist")[1]
        assert len(names) == 393
        for layer in LAYERS:
            if layer == "all":
                continue
            tf = lambda g, x, n: sub(g, x, n, layer)
            xx, nm = tf(g, full, names)
            out = defaultdict(list)
            for seed in SEEDS:
                m = f"{layer}_{seed}"
                path = dest("controlled_members", m, v)
                if not path.is_file():
                    tree(
                        g,
                        v,
                        "controlled_members",
                        "gist",
                        "binary",
                        xx,
                        nm,
                        seed=seed,
                        label=m,
                        kwargs=dict(feature_fraction=0.47, num_threads=1),
                    )
                with np.load(path) as z:
                    for k in ("val", "test", "auto"):
                        out[k].append(z[k])
            output(
                "controlled",
                "tree_" + layer,
                v,
                g,
                {k: np.mean(y, 0) for k, y in out.items()},
                dict(view=layer, seeds=SEEDS, dim=len(nm)),
            )
            if not dest("controlled", "set_" + layer, v).is_file():
                fitnet(
                    g,
                    v,
                    "controlled",
                    "set_gist_mix",
                    SEEDS[:3],
                    read(ROOT / "first_plan.json")["neural"]["steps"],
                    "cpu",
                    transform=tf,
                    alias="set_" + layer,
                )
            print(v, layer, len(nm), round(time.monotonic() - st, 1), flush=True)
    return v


def names(arch, layer):
    if layer == "all":
        return "bag/binary_gist" if arch == "tree" else "extra/set_gist_mix"
    return "controlled/" + arch + "_" + layer


def compare():
    full = []
    stats = []
    copies = []
    deltas = {}
    for arch in ("tree", "set"):
        seeds = SEEDS if arch == "tree" else SEEDS[:3]
        for layer in LAYERS:
            m = names(arch, layer)
            vals = []
            end = []
            meta = []
            for v in VERS:
                y = loadscore(v, m)
                auto = loadscore(v, m, "auto")
                ref = evaluate(v, order(layout(v), y))
                q = layout(v, "auto")
                obs = evaluate_auto(v, q, top(q, order(q, auto)))
                vals.append(ref)
                end.append(obs)
                if arch == "tree":
                    pattern = (
                        "bag_members/binary_gist_"
                        if layer == "all"
                        else "controlled_members/" + layer + "_"
                    )
                    components = [loadscore(v, pattern + str(seed)).astype("f4") for seed in seeds]
                    dim = read(ROOT / f"scores/{pattern}{seeds[0]}/{v}.json")["dim"]
                else:
                    z = np.load(ROOT / f"models/{m}/{v}/individual.npz")
                    components = list(z["test"])
                    dim = read(ROOT / f"scores/{m}/{v}.json")["model_params"]["p"]
                assert np.array_equal(np.mean(components, 0), y)
                for seed, a in zip(seeds, components, strict=True):
                    copies.append(
                        dict(
                            arch=arch,
                            layer=layer,
                            v=v,
                            seed=seed,
                            n3=evaluate(v, order(layout(v), a))["n3"],
                        )
                    )
                full.append(
                    dict(
                        arch=arch,
                        layer=layer,
                        v=v,
                        dim=dim,
                        n3=ref["n3"],
                        p1=ref["p1"],
                        r3=ref["r3"],
                        auto=obs["n3"],
                        hits=obs["recovered"],
                        near=obs["similar"],
                    )
                )
            a = summary(vals)
            b = aggregate(end)
            stats.append(
                dict(
                    arch=arch,
                    layer=layer,
                    dim=dim,
                    n3=a["n3"],
                    p1=a["p1"],
                    r3=a["r3"],
                    auto=b["n3"],
                    hits=b["recovered"],
                    near=b["similar"],
                )
            )
            print(arch, layer, dim, round(a["n3"], 4), round(b["n3"], 4), b["recovered"])
        for first, second in (
            ("position", "pixels"),
            ("pixels", "ocr"),
            ("ocr", "roles"),
            ("ocr", "topics"),
            ("roles", "all"),
            ("topics", "all"),
            ("ocr", "all"),
        ):
            diff = {}
            for f in ("n3", "p1", "auto", "hits", "near"):
                val = lambda k: np.array(
                    [r[f] for r in full if r["layer"] == k and r["arch"] == arch]
                )
                diff[f] = paired(val(second) - val(first))
            deltas[arch + "." + first + "." + second] = diff
    write_csv(DEST / "overall.csv", stats)
    write_csv(DEST / "per_episode.csv", full)
    write_csv(DEST / "individual.csv", copies)
    dump(DEST / "report.json", dict(results=stats, deltas=deltas), True)


if __name__ == "__main__":
    if "--eval" not in sys.argv:
        with ProcessPoolExecutor(9) as pool:
            list(pool.map(work, VERS))
    compare()
