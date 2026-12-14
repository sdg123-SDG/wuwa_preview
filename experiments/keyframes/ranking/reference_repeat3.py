"""Independent parameter initialization groups for the exact-candidate ablation."""

from nets3 import *
from trees3 import tree
from combine3 import *
from diversity3 import decode
from threadpoolctl import threadpool_limits


def plan(tag):
    return {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[tag]


def fit(job):
    tag, v = job
    opts("cpu")
    seeds = plan(tag)
    fam = "check_" + tag
    with threadpool_limits(limits=1):
        g = fold(v)
        t = time.monotonic()
        view = "full"
        xx = {k: x.matrix(view)[0] for k, x in g.items()}
        names = g["fit"].matrix(view)[1]
        for model in ("lambda", "binary"):
            tree(g, v, fam, view, model, xx, names, seed=seeds[0])
        for key in ("bilstm_brief_mix", "set_brief_mix"):
            fitnet(
                g, v, fam, key, seeds[:3], read(ROOT / "first_plan.json")["neural"]["steps"], "cpu"
            )
        print(tag, v, round(time.monotonic() - t, 1), flush=True)
    return v


def compute(results_path="ref_repeat"):
    rows = []
    overall = []
    for tag in ("original", "B", "C", "D", "E"):
        fam = "first" if tag == "original" else "check_" + tag
        names = [fam + "/" + x for x in read(ROOT / "first_plan.json")["members"]]
        reports = defaultdict(list)
        for v in VERS:
            q = layout(v)
            fixed = blend(v, names).astype("f4").astype("f8")
            stems = ["repeat_" + tag + "/tree_" + str(s) for s in plan(tag)]
            bag = (
                loadscore(v, "bag/binary_gist")
                if tag == "original"
                else np.mean([loadscore(v, a).astype("f4") for a in stems], 0).astype("f8")
            )
            z = 0.5 * pergroup(q, fixed) + 0.5 * pergroup(q, bag)
            if tag == "original":
                assert np.allclose(loadscore(v, "fixed"), fixed, atol=1.0e-6)
                assert np.allclose(loadscore(v, "second/pair"), z, atol=1.0e-6)
            for m, a, u in (
                ("fixed", fixed, 0.0),
                ("bag", bag, 0.0),
                ("pair", z, 0.0),
                ("pair_mmr", z, 0.5),
            ):
                d = evaluate(v, decode(v, q, a, ("mmr", u)))
                reports[m].append(d)
                rows.append(dict(v=v, tag=tag, model=m, **d))
            save(ROOT / f"verification/reference_seeds/{tag}/{v}.npz", fixed=fixed, bag=bag, pair=z)
        for m, x in reports.items():
            r = summary(x)
            overall.append(dict(tag=tag, model=m, **r))
            print(tag, m, round(r["n3"], 4), round(r["p1"], 4), round(r["p3"], 4))
    dr = ROOT / "tables" / results_path
    write_csv(dr / "overall.csv", overall)
    write_csv(dr / "per_episode.csv", rows)
    dump(dr / "report.json", overall, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=9)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("tags", nargs="*", default=list("BCDE"))
    args = p.parse_args()
    if not args.eval:
        with ProcessPoolExecutor(args.jobs) as pool:
            print(list(pool.map(fit, [(b, v) for b in args.tags for v in VERS])))
    if not args.fit_only:
        compute()
