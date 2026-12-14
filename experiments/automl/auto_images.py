from pathlib import Path
import sys, collections, json, numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent.parent
sys.path[:0] = [str(R / "keyframes_20261212"), str(R / "progressive_20261212")]
from information3 import screen_words, norm
from base3 import VERS, split, readcsv, ROOT, CLASSES, layout, refs
from metrics3 import hdist, h, order
from deployed3 import evaluate_auto, top

O = []
for v in VERS:
    q = layout(v, "many_auto")
    m = np.load(HERE / f"A36/rank_{v}.npz")["many"]
    xx = top(q, order(q, m))
    raw, typ, j = screen_words(v, split(v)[0])
    lab = refs(v)
    keys = [
        a
        for a in readcsv(ROOT / "tables/evidence/audit_keys.csv")
        if a["method"] == "any_second" and a["episode"] == v
    ]
    for n in [2, 3]:
        sel = [s[:n] for s in xx]
        a = evaluate_auto(v, q, sel)
        px = set(t for z in sel for t in z)
        dup = [hdist(h(v)[t], h(v)[s]) < 12 for z in sel for s in z for t in z if s < t]
        count = 0
        for row in keys:
            r = lab[int(row["j"])]
            count += int(
                any(
                    (row["word"], CLASSES.index(row["category"])) in typ[t]
                    and r["start"] <= t < r["end"]
                    for t in px
                )
            )
        O.append(
            dict(
                v=v,
                n=n,
                proposed=len(px),
                hit=a["recovered"],
                typed=count,
                pairs=len(dup),
                dups=int(sum(dup)),
            )
        )
(HERE / "flaml_images.json").write_text(json.dumps(O))
for n in [2, 3]:
    print(
        n,
        {
            k: sum(z[k] for z in O if z["n"] == n)
            for k in ["proposed", "hit", "typed", "pairs", "dups"]
        },
    )
