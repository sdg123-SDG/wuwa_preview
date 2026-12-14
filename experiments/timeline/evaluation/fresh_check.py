"""Retrain in a new directory, using the same seed, while forbidding all optional encoders."""

import strict_replay
from common import *
import deep, torch, time


def fresh():
    deep.configure()
    store = ROOT / "verification/retrained"
    store.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(dir=store, prefix="repeat_"))
    old = deep.path_for
    deep.path_for = lambda mode, family, setting, kind, seed: (
        fresh / (setting + "_" + kind + "_" + str(seed))
    )
    ret = []
    for v, st, kind, i in [
        ("3.0", "clean_plain", "asrf", 0),
        ("3.7", "clean_plain", "mix", 1),
        ("3.8", "clean", "tcn", 2),
    ]:
        args = ("isolated", "counts", st, kind, i)
        here = deep.path_for(*args) / v
        compare = old(*args) / v
        deep.fit_one(v, *args, "cuda")
        q, z = [read(d / "out.json") for d in (here, compare)]
        for k in ("seed", "best", "train", "val", "steps", "parameters", "slices"):
            assert q[k] == z[k], k
        err = {}
        with np.load(here / "scores.npz") as a, np.load(compare / "scores.npz") as b:
            for name in ("p", "pred", "validation", "valid_p", "valid_raw"):
                err[name] = float(np.max(np.abs(a[name] - b[name])))
        a, b = [
            torch.load(d / "model.pt", map_location="cpu", weights_only=True)
            for d in (here, compare)
        ]
        err["weight"] = max(float(torch.max(torch.abs(a[k] - b[k]))) for k in a)
        ret.append(
            dict(
                name=here.parent.name,
                test=v,
                step=q["best"],
                found=here.relative_to(ROOT).as_posix(),
                errors=err,
            )
        )
        print(v, err, flush=True)
        dump(fresh / "test.json", ret, True)
    assert all(max(x["errors"].values()) < 3e-5 for x in ret)
    dump(store / "last.json", ret, True)


if __name__ == "__main__":
    fresh()
