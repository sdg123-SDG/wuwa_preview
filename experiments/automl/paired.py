"""Design-matched post hoc comparisons of nine paired episode predictions."""

from pathlib import Path
import json, numpy as np, sys, os, csv
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
R = HERE.parent.parent
P = R / "progressive_20261212"
K = R / "keyframes_20261212"
sys.path.insert(0, str(P))
from common import VERS, read
from episode_score import segment_p, annotations, cutscore, topic_score
from diagnostics import by_cut


def loadcsv(path):
    return list(csv.DictReader(path.open(encoding="utf-8-sig")))


def strict(v, cuts, lab):
    y, ref = annotations(v)
    M = by_cut(y, ref, cuts)
    return int(
        sum(
            y[b - 1] == y[b] == lab[c - 1] == lab[c]
            for i, j in M.items()
            for b, c in [(ref[i], cuts[j])]
        )
    )


inp = read(HERE / "flaml.json")
res = inp["results"]
ov = read(HERE / "eda.json")["versions"]
audit = loadcsv(P / "diagnostics/block_errors.csv")
assert len(audit) == 2204
fixed = {r["v"]: r for r in loadcsv(K / "tables/analysis/budget.csv") if r["method"] == "two"}
ref = {r["v"]: r for r in loadcsv(K / "tables/analysis/reference.csv") if r["model"] == "average"}
rng = np.random.default_rng(20261212)
sample = rng.integers(0, len(VERS), (10000, len(VERS)))
paired = {}
fold = {}
for v in VERS:
    z = ov[v]
    main = np.load(P / f"deliver/v{v}/seconds.npz")
    r1 = [r for r in audit if r["episode"] == v]
    y = [r["target"] for r in r1]
    f = f1_score(
        y, [r["ensemble"] for r in r1], labels=np.unique(y), average="macro", zero_division=0
    )
    am = np.load(HERE / f"A36/boundary_{v}.npz")
    at = np.load(HERE / f"A36/topic_{v}.npz")["p"]
    assert len(am["equal"]) == len(main["equal_cuts"])
    row = {
        "ocr": (f, res[v]["rules_end"]),
        "theme": (z["topic"]["F"], res[v]["natural_F"]),
        "boundary": (z["cuts"]["F10"], res[v]["natural_F10"]),
        "raw": (topic_score(v, main["raw"])["F"], res[v]["second_F"]),
        "equal": (cutscore(v, main["equal_cuts"])["F10"], res[v]["equal_F10"]),
        "same": (cutscore(v, main["equal_cuts"])["S10"], res[v]["equal_S10"]),
        "ref": (float(ref[v]["n3"]), res[v]["ref_n3"]),
        "two": (float(fixed[v]["n3"]), res[v]["two_n3"]),
        "web": (float(z["match"]["n3"]), res[v]["two_n3"]),
    }
    for label, maincut, mainlab in [
        ("natural", "cuts", "topic"),
        ("equal", "equal_cuts", "equal_topic"),
    ]:
        pr = segment_p(at, am[label])
        row[label + "_both"] = (strict(v, main[maincut], main[mainlab]), strict(v, am[label], pr))
    for k in row:
        paired.setdefault(k, []).append(row[k])
    fold[v] = row


def changes(p):
    a, b = np.array(p).T
    d = a - b
    lo, hi = np.quantile(d[sample].mean(1), [0.025, 0.975])
    return dict(
        main=a.mean(),
        auto=b.mean(),
        diff=d.mean(),
        lo=lo,
        hi=hi,
        up=int((d > 1e-9).sum()),
        down=int((d < -1e-9).sum()),
        by_episode=d.tolist(),
    )


rows = {
    k: changes(a) if not k.endswith("both") else np.sum(a, axis=0).tolist()
    for k, a in paired.items()
}
assert round(rows["ocr"]["main"], 4) == 0.6593 and round(rows["two"]["main"], 4) == 0.3189
assert rows["natural_both"][0] == 236 and rows["equal_both"][0] == 232
(HERE / "paired.json").write_text(
    json.dumps(dict(rows=rows, raw=fold), indent=1, ensure_ascii=False)
)
for k, a in rows.items():
    if not isinstance(a, dict):
        print(k, a)
        continue
    print(
        k, " ".join(f"{a[q]:.5f}" for q in ["main", "auto", "diff", "lo", "hi"]), a["up"], a["down"]
    )
