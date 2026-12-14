"""Rebuild both raw image passes on audited and uniformly sampled frames. No reading of the stored transcriptions by the reader."""

import strict_replay
from common import *
from run_openocr import read_frame, make_reader
from concurrent.futures import ProcessPoolExecutor
import csv
from threadpoolctl import threadpool_limits


def test(v):
    threadpool_limits(limits=1)
    g = gold()
    sec = set(g["t"][(g["src"] != "bulk") & (g["v"] == v)].astype(int).tolist())
    n = read(PREP / f"v{v}.json")["seconds"]
    other = set()
    rng = np.random.default_rng(SEED + 6729 + int(v[-1]))
    intervals = np.linspace(0, n, 11).astype(int)
    for a, b in zip(intervals, intervals[1:]):
        other.add(int(rng.choice([t for t in range(a, b) if t not in sec])))
    reader = make_reader()
    rows = []
    selected = sec | other
    for size in (960, 1280):
        reader[3].limit_side_len = size
        raw = (
            frames(v)
            if size == 960
            else (f for p in sorted((ROOT / "native" / v).glob("*.json")) for f in read(p))
        )
        for t, item in enumerate(raw):
            if t not in selected:
                continue
            assert item["second"] == t
            inp = dict(
                episode=v, second=t, frame=f"data/frames/{v}/t_{t:06d}.jpg", height=720, width=1280
            )
            fresh = read_frame(inp, reader)["blocks"]
            cached = item["blocks"]
            assert [(d["text"], d["quad_px"]) for d in fresh] == [
                (d["text"], d["quad_px"]) for d in cached
            ], (v, t, size)
            err = max(
                (
                    abs(u[k] - q[k])
                    for u, q in zip(fresh, cached, strict=True)
                    for k in ("rec_confidence", "det_confidence")
                ),
                default=0.0,
            )
            assert err <= 1.0e-5
            rows.append(
                dict(
                    episode=v,
                    second=t,
                    subset="explicit" if t in sec else "random",
                    scale=size,
                    n=len(fresh),
                    error=err,
                    frame=sha(PROJECT / inp["frame"]),
                )
            )
    assert len(rows) == len(selected) * 2
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=9) as pool:
        checks = [q for r in pool.map(test, VERS) for q in r]
    assert len(checks) == 1404
    dump(ROOT / "verification/pixels.json", checks, True)
    print(
        "pixel inputs",
        len(checks),
        "boxes",
        sum(t["n"] for t in checks),
        "error",
        max(t["error"] for t in checks),
        flush=True,
    )
