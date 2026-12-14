"""A second detector pass for multi-scale OpenOCR; frame-independent and resumable."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from common import ROOT, PROJECT, OLD, VERS, gold, read, dump
from run_openocr import make_reader, read_frame, crop_line, recognize


def init(long_edge):
    global reader
    reader = make_reader()
    reader[3].limit_side_len = long_edge


def large_frame(v, t):
    det, rec, keys, prep, post = reader
    path = f"data/frames/{v}/t_{t:06d}.jpg"
    img = cv2.imread(str(PROJECT / path))
    assert img.shape[:2] == (720, 1280)
    scaled = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    prob = det.run(None, {det.get_inputs()[0].name: prep(scaled).astype("f4")})[0]
    polygons, scores = post(prob, img.shape[:2])
    items = []
    for poly, s in zip(polygons, scores):
        word, conf = recognize(crop_line(img, poly), rec, keys)
        items.append(
            dict(
                text=word,
                rec_confidence=conf,
                det_confidence=float(s),
                quad_px=poly.astype(int).tolist(),
            )
        )
    return dict(episode=v, second=t, frame=path, width=1280, height=720, blocks=items)


def native(job):
    v, times = job
    target = ROOT / "native" / v / f"{times[0]:06d}.json"
    if target.is_file():
        rows = read(target)
        assert [r["second"] for r in rows] == times
        return len(rows)
    rows = [
        read_frame(
            dict(
                episode=v, second=t, frame=f"data/frames/{v}/t_{t:06d}.jpg", width=1280, height=720
            ),
            reader,
        )
        for t in times
    ]
    dump(target, rows)
    return len(times)


def high(key):
    v, t = key
    return large_frame(v, t)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["high", "native"])
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.mode == "high":
        g = gold()
        inputs = sorted(set(zip(g["v"].tolist(), g["t"].tolist())))
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(1920,)) as pool:
            out = list(pool.map(high, inputs, chunksize=2))
        dump(ROOT / "large_reviewed.json", out)
        print("large pass", len(out), flush=True)
    else:
        jobs = []
        for v in VERS:
            times = sorted(int(p.stem[2:]) for p in (PROJECT / "data/frames" / v).glob("t_*.jpg"))
            assert times == list(range(len(times)))
            jobs.extend((v, times[a : a + 60]) for a in range(0, len(times), 60))
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init, initargs=(1280,)) as pool:
            done = 0
            for n in pool.map(native, jobs):
                done += n
                if done // 4000 != (done - n) // 4000:
                    print("native", done, flush=True)
        print("native complete", done, flush=True)
