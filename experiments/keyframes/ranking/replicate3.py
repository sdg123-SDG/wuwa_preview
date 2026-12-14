"""Repeat the compact automatic pipeline from scratch with disjoint seeds. No repeated hyperparameter changes."""

import jitter3 as jt
import jitter_net3 as jn
from trees3 import tree, fold
from inference3 import *
from concurrent.futures import ProcessPoolExecutor
from time import monotonic


def run_trial(job):
    test, series = job
    st = monotonic()
    opts("cpu")
    seeds = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[series]
    fam = "repeat_" + series
    with threadpool_limits(limits=1):
        g = fold(test)
        view = "gist"
        names = g["fit"].matrix(view)[1]
        x = {k: d.matrix(view)[0] for k, d in g.items()}
        members = []
        for seed in seeds:
            tag = "tree_" + str(seed)
            tree(
                g,
                test,
                fam,
                view,
                "binary",
                x,
                names,
                seed=seed,
                label=tag,
                kwargs=dict(
                    feature_fraction=0.47, num_leaves=9, min_data_in_leaf=52, lambda_l2=2.0
                ),
            )
            members.append(fam + "/" + tag)
        del g, x
        for mode in ("auto", "phase5", "phase10", "shift-3", "shift3"):
            d, memo = apply(test, mode, members)
            if mode == "auto":
                for m in members:
                    assert np.allclose(loadscore(test, m, mode), memo[m], atol=1e-6)
            save(
                cachepath(mode, fam + "/bag", test),
                t=d.t,
                v=test,
                mode=mode,
                y=np.mean([memo[k] for k in members], 0),
            )
            save(
                cachepath(mode, fam + "/first", test), t=d.t, v=test, mode=mode, y=memo[members[0]]
            )
        print(series, test, "tree", round(monotonic() - st), flush=True)
        jt.process_jitter((test, ["plain"], fam + "/jitter", seeds[:2]))
        jn.worker_net((test, ["plain_pgl_top"], fam + "/shift_net", seeds[:3]))
        print(series, test, "repeat", round(monotonic() - st), flush=True)
    return series + test


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("series", nargs="*", default=["B", "C"])
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    assert set(a.series) <= set(["B", "C", "D", "E"])
    with ProcessPoolExecutor(a.workers) as pool:
        print(list(pool.map(run_trial, [(v, r) for v in VERS for r in a.series])))
