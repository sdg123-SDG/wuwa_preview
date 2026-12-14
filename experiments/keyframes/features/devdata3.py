"""Recover upstream validation layouts for per-fold policy choice without the outer labels."""

from base3 import *
from audit3 import build
from features3 import static, cross
from phases3 import regenerate
from extra3 import worker
from inference3 import predict_one, data, cachepath, opts, threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import time

MODES = ("auto", "phase5", "phase10", "shift3", "shift-3")


def layouts(v):
    tr, val = split(v)
    root = UP / "joint/isolated_counts/three/valid" / v
    meta = read(root / "out.json")
    assert meta["test"] == v and meta["val"] == val and tuple(meta["train"]) == tr
    with np.load(root / "scores.npz") as z:
        cuts = z["valid_cuts"]
        n = len(z["valid_p"])
        assert np.array_equal(z["natural"], np.load(UP / f"deliver/v{v}/seconds.npz")["cuts"])
    assert n == dur(val) and set(tr).isdisjoint([v, val])
    edge = [0] + list(map(int, cuts)) + [n]
    work = [(a, b) for a, b in zip(edge, edge[1:])]
    build(val, work, phraw(val), "dev_auto")
    for mode in MODES[1:]:
        regenerate(val, mode, "dev_")
    return dict(
        test=v,
        val=val,
        train=tr,
        upstream=str(root.relative_to(PROJECT)),
        source_sha256=sha(root / "scores.npz"),
        groups=len(work),
    )


def process(test):
    ts = time.monotonic()
    with threadpool_limits(limits=1):
        opts("cpu")
        meta = layouts(test)
        tr, val = split(test)
        modes = ["dev_" + m for m in MODES]
        for mode in modes:
            static(val, mode)
            cross(val, mode, tr, force=True)
        worker((val, modes, False))
        models = read(ROOT / "devplan.json")["targets"]
        maxerr = 0.0
        for mode in ["ref"] + modes:
            # Reference selection verifies replay on the original B validation subset only.
            d = data([val], tr, mode)
            memo = {}
            for name in models:
                predict_one(d, name, memo, owner=test)
            for name, score in memo.items():
                if mode == "ref":
                    from combine3 import loadscore

                    mask = np.isin(d.t, flat(test_labs(val, True)))
                    ref = loadscore(test, name, "val")
                    err = float(np.abs(score[mask] - ref).max())
                    # Validation was predicted on B groups only. Inference includes other queries and applies no batch statistics.
                    assert err < 5e-5, (test, name, err)
                    maxerr = max(maxerr, err)
                else:
                    save(
                        cachepath(mode, name, val),
                        v=val,
                        mode=mode,
                        t=d.t,
                        y=score,
                        owner=test,
                        train=tr,
                    )
        print(test, val, maxerr, round(time.monotonic() - ts, 1), flush=True)
        return dict(meta, maxerr=maxerr)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(process, VERS))
    dump(
        ROOT / "verification/devdata.json", dict(splits=rows, plan=sha(ROOT / "devplan.json")), True
    )
