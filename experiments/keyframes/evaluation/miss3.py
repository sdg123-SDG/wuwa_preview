"""What happened to the 420 annotated chapters? Summaries here are descriptive only, never passed to inference."""

from deployed3 import *
from brief3 import inputs
from analysis3 import T


def analyze():
    rows = []
    for v in VERS:
        q, y, z = inputs(v, ROOT / "consensus")
        matches = match_intervals(q, refs(v))
        estimates = []
        for r, k in slices(q):
            estimates.append(np.array(r["t"])[np.argsort(-y[k], kind="stable")].tolist())
        for g in test_labs(v):
            ix = matches.get(g["j"], (None, 0.0))[0]
            labs = [t for t, k in zip(g["t"], g["g"]) if k > 0]
            if ix is None or set(labs) & set(z[ix]):
                continue
            rank = estimates[ix]
            indices = [j + 1 for j, t in enumerate(rank) if t in labs]
            if not indices:
                continue
            best = indices[0]
            rows.append(
                dict(
                    v=v,
                    j=g["j"],
                    topic=g["topic"],
                    start=g["start"],
                    end=g["end"],
                    n=len(labs),
                    first_rank=best,
                    staged="1–3"
                    if best <= 3
                    else "4–6"
                    if best <= 6
                    else "7–10"
                    if best <= 10
                    else "11+",
                    nearby=int(bool(match_distance(v, labs, z[ix], 2, 6))),
                    similar=int(bool(match_distance(v, labs, z[ix], None, 6))),
                    target=rank[best - 1],
                    selected=" ".join(map(str, z[ix])),
                    topic_correct=int(g["topic"] == q[ix]["topic"]),
                )
            )
    write_csv(T / "misses.csv", rows)
    dump(
        T / "misses.json",
        dict(
            n=len(rows),
            stages=Counter(x["staged"] for x in rows),
            nearby=sum(r["nearby"] for r in rows),
            similar=sum(r["similar"] for r in rows),
            multi=sum(r["n"] > 1 for r in rows),
            wrong_topic=sum(not r["topic_correct"] for r in rows),
        ),
        True,
    )


if __name__ == "__main__":
    analyze()
