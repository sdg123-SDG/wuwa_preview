"""Break down missing historical selections separately from boundary errors in the temporal folds."""

from base3 import *

PLAN = read(ROOT / "prospective_plan.json")
OUT = lambda te: ROOT / "chrono" / te / "operational"
from deployed3 import evaluate_auto
from metrics3 import h, hdist


def main():
    records = []
    totals = []
    for te in PLAN["targets"]:
        q = read(OUT(te) / "candidates.json")
        picks = read(OUT(te) / "decisions.json")["ensemble_both_top"]
        with np.load(OUT(te) / "predictions.npz") as z:
            score = z["ensemble_both"]
        order = {
            r["j"]: {
                int(r["t"][j]): i + 1 for i, j in enumerate(np.argsort(-score[sl], kind="stable"))
            }
            for r, sl in slices(q)
        }
        detail = evaluate_auto(te, q, picks, details=True)
        HH = h(te)
        counts = Counter()
        for r in detail:
            ref = refs(te)[r["ref_idx"]]
            sel = list(map(int, r["pos"].split()))
            j = r["auto"]
            reason = (
                "unmatched"
                if j == None
                else "hit"
                if r["hit"]
                else "outside"
                if r["ceiling"] == 0
                else "miss"
            )
            cand = [] if j == None else picks[j]
            rank = min([order[j][x] for x in sel if j != None and x in order[j]], default=0)
            dist = [(abs(x - y), int(hdist(HH[x], HH[y]))) for x in sel for y in cand]
            near = any(a <= 2 and b <= 6 for a, b in dist)
            dup = any(b <= 6 for a, b in dist)
            counts[reason] += 1
            if reason == "miss":
                counts["near"] += int(near)
                counts["similar"] += int(dup)
                counts["next3"] += int(4 <= rank <= 6)
            records.append(
                dict(
                    te=te,
                    topic=ref["topic"],
                    reason=reason,
                    rank=rank,
                    near=int(near),
                    similar=int(dup),
                    ptopic="" if j == None else q[j]["topic"],
                    **r,
                )
            )
        assert len(detail) == sum(counts[x] for x in ("miss", "outside", "hit", "unmatched"))
        totals.append(
            dict(
                v=te,
                n=len(detail),
                **{
                    k: counts[k]
                    for k in ("miss", "outside", "hit", "unmatched", "near", "similar", "next3")
                },
            )
        )
    base = ROOT / "tables/chron_stress"
    print(totals)
    write_csv(base / "causes.csv", records)
    write_csv(base / "causes_totals.csv", totals)


if __name__ == "__main__":
    main()
