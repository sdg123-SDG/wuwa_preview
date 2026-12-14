"""Second, label-free candidate schedule. Keep the exact automatic chapter intervals."""

from base3 import *
from kf_api import candidates
from features3 import run
from extra3 import worker, ProcessPoolExecutor
import argparse


def regenerate(v, mode, prefix=""):
    t = layout(v, prefix + "auto")
    h = phraw(v)
    n = len(h)
    rows = []
    if mode == "steady":
        z = np.load(ROOT / f"seconds/{v}.npz")["motion"]
    for q in t:
        s = q["start"]
        e = q["end"]
        if mode.startswith("phase"):
            step = int(mode[5:])
            a = step * ((s + step // 2) // step)
            b = min(n, step * ((e + step // 2) // step))
            new = (
                [(j, int(k == "切")) for j, k in candidates(a, b, n, h) if s <= j < e]
                if a < b
                else []
            )
        elif mode.startswith("shift"):
            d = int(mode[5:])
            a = max(0, s + d)
            b = min(n, e + d)
            new = [(j, int(k == "切")) for j, k in candidates(a, b, n, h) if s <= j < e]
        elif mode == "steady":
            # Nominate a nearby steady frame for each change, no relevance labels.
            times = q["t"]
            new = []
            for i, t0 in enumerate(times):
                last = min(e, t0 + 4, times[i + 1] if i + 1 < len(times) else e)
                # A transition should be followed by stability.
                r = range(t0, last)
                cost = [z[j, 5] + 0.45 * z[j, 1] + 2 * (j - t0) for j in r]
                new.append((int(r[np.argmin(cost)]), q["cut"][i]))
        else:
            raise ValueError(mode)
        if not new:
            new = list(zip(q["t"], q["cut"]))
        assert 0 < len(new) <= 36 and all(s <= j < e for j, k in new)
        rows.append(dict(q, t=[t for t, k in new], cut=[k for t, k in new]))
    dump(ROOT / "layout" / (prefix + mode) / (v + ".json"), rows)


def create(modes, extra=True):
    for mode in modes:
        for v in VERS:
            regenerate(v, mode)
    run(modes)
    if extra:
        with ProcessPoolExecutor(9) as pool:
            print("views", len(list(pool.map(worker, [(v, modes, False) for v in VERS]))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="*", default=["phase10", "phase5", "steady", "shift-3", "shift3"])
    args = p.parse_args()
    create(args.modes)
