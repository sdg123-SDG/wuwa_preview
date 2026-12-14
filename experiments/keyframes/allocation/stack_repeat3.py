"""Sensitivity to all four extra cross-fitting seed pairs. Run in two independent CPU pools."""

from base3 import *
import subprocess, shlex
from concurrent.futures import ThreadPoolExecutor

PLAN = read(ROOT / "allocator_repeat.json")


def launch(tag):
    root = ROOT / "rerank_repeats" / tag
    root.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        KEYFRAME_CALIB=tag,
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="2026",
    )
    with (root / "fit.log").open("a", encoding="utf-8") as f:
        for cmd in ("stack_base3.py --jobs 13", "stack_meta3.py"):
            parts = cmd.split()
            print(tag, cmd, flush=True)
            subprocess.run(
                [sys.executable, "-u", str(ROOT / parts[0])] + parts[1:],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
                cwd=PROJECT,
            )
    for v in VERS:
        s = read(root / f"second/{v}/meta.json")
        assert (tuple(s["train"]), s["validation"]) == split(v) and s["test"] == v
        assert (
            s["seeds"]
            == {**read(ROOT / "repeat_plan.json"), **read(ROOT / "confirm3.json")}[tag][:2]
        )
    dump(
        root / "done.json",
        dict(group=tag, control=sha(ROOT / "allocator_repeat.json"), episodes=VERS),
    )
    return tag


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        print(list(pool.map(launch, PLAN["groups"][1:])))
