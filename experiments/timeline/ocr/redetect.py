"""Real second-pass detection and recognition. Recompute polygons and crops from pixels."""

from common import *
from run_openocr import make_reader, read_frame, DBPostProcess, DetPreProcess
from concurrent.futures import ProcessPoolExecutor
import argparse

CONF = {"openwide": (1280, 0.28, 0.46, 2.0), "litewide": (960, 0.28, 0.46, 2.0)}


def init(tag):
    global reader
    det, rec, alphabet, prep, _ = make_reader()
    limit, threshold, score, unclip = CONF[tag]
    prep.limit_side_len = limit
    reader = (
        det,
        rec,
        alphabet,
        prep,
        DBPostProcess(thresh=threshold, box_thresh=score, unclip_ratio=unclip),
    )


def run(j):
    tag, v, ts = j
    path = ROOT / "redetect" / tag / v / (f"{ts[0]:06d}.json")
    if path.is_file():
        rows = read(path)
        assert [r["second"] for r in rows] == ts
        return len(ts)
    rows = []
    for t in ts:
        f = dict(
            episode=v, second=t, frame=f"data/frames/{v}/t_{t:06d}.jpg", width=1280, height=720
        )
        rows.append(read_frame(f, reader))
    dump(path, rows)
    return len(ts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", choices=list(CONF))
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    jobs = []
    for v in VERS:
        n = read(PREP / f"v{v}.json")["seconds"]
        jobs.extend((a.tag, v, list(range(t, min(n, t + 60)))) for t in range(0, n, 60))
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=init, initargs=(a.tag,)) as pool:
        count = 0
        for n in pool.map(run, jobs):
            count += n
            if count // 5000 > (count - n) // 5000:
                print(a.tag, count, flush=True)
    assert count == 34315
    print(a.tag, count, flush=True)
