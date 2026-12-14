"""Independent budget audit after the machine choices."""

from brief3 import *
from evidence3 import measure, keys, aggregate, evaluate_auto
from itertools import chain


def audit():
    stats = defaultdict(list)
    details = []
    for v in VERS:
        q, y, t = inputs(v)
        raw, typed, imp = screen_words(v, split(v)[0])
        tests = {k: allocate(v, q, y, t, k, imp=imp) for k in ALL_POLICIES}
        prof = keys(v)
        for k, proposed in tests.items():
            m = evaluate_auto(v, q, proposed)
            e = measure(v, sum(proposed, []), prof, raw, typed)
            dist = Counter(map(len, proposed))
            rec = dict(
                **m,
                typed=e["typed"],
                words=e["text"],
                chapter_coverage=e["covered_chapters"],
                n0=dist[0],
                n1=dist[1],
                n2=dist[2],
                n3frames=dist[3],
            )
            stats[k].append(rec)
            details.append(dict(policy=k, v=v, **rec))
    final = []
    for k, rows in stats.items():
        u = aggregate(rows)
        for field in ("typed", "words", "chapter_coverage", "n0", "n1", "n2", "n3frames"):
            u[field] = sum(d[field] for d in rows)
        final.append(dict(policy=k, **u))
        print(
            k,
            u["proposed"],
            u["recovered"],
            u["similar"],
            u["typed"],
            u["n1"],
            u["n2"],
            *[
                (round(u[z], 4) if u[z] is not None else None)
                for z in ("n3", "hit", "all_precision", "duplicate")
            ],
        )
    root = ROOT / "tables/brief"
    write_csv(root / "overall.csv", final)
    write_csv(root / "per_episode.csv", details)
    dump(root / "summary.json", final, True)


if __name__ == "__main__":
    audit()
