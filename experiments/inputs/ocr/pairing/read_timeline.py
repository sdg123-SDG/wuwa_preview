"""Run the experiment-one OpenOCR reader at the project's original one-second timestamps."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from read_reviewed import initialize, process
from run_openocr import PROJECT

HERE = Path(__file__).resolve().parent
DEST = HERE / "seconds"
CHUNK = 120


def part(job):
    episode, keys = job
    dst = DEST / f"{episode}_{keys[0]:06d}.jsonl"
    if dst.exists():
        rows = [json.loads(s)["second"] for s in dst.read_text().splitlines()]
        if rows != keys:
            raise RuntimeError(f"incomplete chunk {dst}")
        return len(rows)
    tmp = dst.with_suffix(".tmp")
    with tmp.open("w") as fp:
        for t in keys:
            row = process((episode, t))
            fp.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, dst)
    return len(keys)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    jobs = []
    for i in range(9):
        v = f"3.{i}"
        files = (PROJECT / "data/frames" / v).glob("t_*.jpg")
        seconds = sorted(int(p.stem[2:]) for p in files)
        assert seconds == list(range(len(seconds)))
        for j in range(0, len(seconds), CHUNK):
            jobs.append((v, seconds[j : j + CHUNK]))
    assert sum(len(keys) for _, keys in jobs) == 34315
    with ProcessPoolExecutor(max_workers=24, initializer=initialize) as pool:
        done = 0
        for got in pool.map(part, jobs, chunksize=1):
            done += got
            if done // 3000 != (done - got) // 3000:
                print("processed", done, flush=True)
    print("complete", done, flush=True)
