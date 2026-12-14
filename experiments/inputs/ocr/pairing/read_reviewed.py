"""Run the unchanged OpenOCR settings on frames with explicitly reviewed reference boxes."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_openocr import PROJECT, make_reader, read_frame


def initialize():
    global reader
    reader = make_reader()


def process(key):
    v, t = key
    row = dict(episode=v, second=t, frame=f"data/frames/{v}/t_{t:06d}.jpg", width=1280, height=720)
    return read_frame(row, reader)


if __name__ == "__main__":
    with np.load(PROJECT / "data/datasets/ds_task2_final_20261120/level2_ocr_block.npz") as z:
        explicit = (z["screen_status"] == "reviewed") & np.isin(
            z["label_source"], ["accept", "edit"]
        )
        keys = sorted(
            {
                (str(v).removeprefix("v"), int(t))
                for v, t in zip(z["video"][explicit], z["rep_t"][explicit])
            }
        )
    target = HERE / "reviewed_openocr.jsonl"
    temp = target.with_suffix(".tmp")
    with ProcessPoolExecutor(max_workers=10, initializer=initialize) as pool, temp.open("w") as fp:
        for i, row in enumerate(pool.map(process, keys, chunksize=2), 1):
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(i, "/", len(keys), flush=True)
    os.replace(temp, target)
