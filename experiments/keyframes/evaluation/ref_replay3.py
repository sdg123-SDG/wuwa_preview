"""Reload each saved model that contributes to the averaged reference comparison.
Replay reads query layouts and purely predictive features. The separate integrity check may read saved scores.
"""

from inference3 import *
from metrics3 import order
from combine3 import pergroup

TAGS = read(ROOT / "consensus_plan.json")["groups"]
P = ROOT / "verification/ref_replay"


def predict_record(v):
    opts("cpu")
    tr, val = split(v)
    with threadpool_limits(limits=1):
        d = data([v], tr)
        memo = {}
        scores = []
        assert all("g" not in r and "topic" not in r for r in d.q)
        for tag in TAGS:
            fam = "first" if tag == "original" else "check_" + tag
            names = [fam + "/" + name for name in read(ROOT / "first_plan.json")["members"]]
            ns = {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[tag]
            bag = [
                ("bag_members/binary_gist_" if tag == "original" else "repeat_" + tag + "/tree_")
                + str(seed)
                for seed in ns
            ]
            a = (
                np.average([pergroup(d.q, predict_one(d, name, memo)) for name in names], axis=0)
                .astype("f4")
                .astype("f8")
            )
            b = np.mean([predict_one(d, name, memo) for name in bag], axis=0).astype("f8")
            scores.append(0.5 * pergroup(d.q, a) + 0.5 * pergroup(d.q, b))
        z = np.mean(scores, axis=0)
        s = order(d.q, z)
        save(P / f"{v}.npz", t=d.t, groups=np.stack(scores), average=z, train=tr, test=v, valid=val)
        dump(
            P / f"{v}.json",
            [
                dict(
                    index=r["j"] + 1,
                    episode=v,
                    start=r["start"],
                    end=r["end"],
                    times=[r["t"][k] for k in s[r["j"]]],
                )
                for r in d.q
            ],
        )
    return v


def check(v):
    q = layout(v)
    ref = []
    assert len(q) == len(read(P / f"{v}.json"))
    reconstructed = read(P / f"{v}.json")
    files = []
    for tag in TAGS:
        path = ROOT / f"verification/reference_seeds/{tag}/{v}.npz"
        with np.load(path) as a:
            ref.append(a["pair"])
        files.append(sha(path))
    with np.load(P / f"{v}.npz") as z:
        assert np.array_equal(z["t"], flat(q))
        err = float(np.max(abs(z["groups"] - np.stack(ref))))
        assert err < 3e-5, (v, err)
        count = 0
        for j, x in enumerate(ref):
            assert order(q, x) == order(q, z["groups"][j]), (v, j)
        oracle = order(q, np.mean(ref, axis=0))
        assert oracle == order(q, z["average"])
        for r, rec in zip(q, reconstructed, strict=True):
            assert rec["times"] == [r["t"][i] for i in oracle[r["j"]]]
            count += len(rec["times"])
    return dict(
        v=v,
        train=split(v)[0],
        valid=split(v)[1],
        max_abs=err,
        candidates=len(flat(q)),
        top=count,
        models=5 * (5 + 2 + 3 + 3),
        reference_sha=files,
        replay_sha=sha(P / f"{v}.npz"),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(predict_record, VERS))
    records = [check(v) for v in VERS]
    dump(P / "manifest.json", records, True)
    print(
        sum(r["models"] for r in records),
        "fitted components,",
        sum(r["candidates"] for r in records),
        "scores and",
        sum(r["top"] for r in records),
        "selections checked. Maximum error",
        max(r["max_abs"] for r in records),
    )
