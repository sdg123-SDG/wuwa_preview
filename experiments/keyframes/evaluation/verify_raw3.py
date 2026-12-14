"""Validate deterministic recomputation on all raw frames; the pilot cache is only used to quantify numerical drift."""

from pixels3 import *


def one(v):
    with np.load(pxpath(v)) as z:
        arrays = {k: z[k] for k in z.files}
    changes = {}
    old = ROOT / f"pilot_cv/pixels/{v}.npz"
    if old.is_file():
        with np.load(old) as z:
            for k, x in arrays.items():
                y = z[k]
                indices = np.flatnonzero(np.any((x != y).reshape(len(x), -1), axis=1))
                changes[k] = dict(
                    rows=len(indices),
                    peak=float(np.abs(x.astype("f4") - y).max()),
                    value_count=int((x != y).sum()),
                )
                if k == "stat":
                    changes[k]["columns"] = np.flatnonzero(np.any(x != y, axis=0)).tolist()
    for j in range(dur(v)):
        d = pic(v, j)
        for k, u in zip(("image", "hist", "stat", "edge"), d):
            assert np.array_equal(arrays[k][j], u), (v, j, k)
    print(
        v,
        len(arrays["image"]),
        changes.get("stat", {}).get("rows"),
        changes.get("edge", {}).get("rows"),
        flush=True,
    )
    return v, dict(files=dur(v), differences=changes)


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        r = dict(pool.map(one, VERS))
    dump(
        ROOT / "verification/numeric.json",
        dict(rows=sum(x["files"] for x in r.values()), all_exact=True, episodes=r),
        True,
    )
