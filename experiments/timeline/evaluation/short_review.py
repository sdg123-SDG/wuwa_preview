"""Determine whether missing cuts or wrong topic votes coexist in short-chapter errors."""

from episode_score import *
from diagnostics import by_cut, write_csv
from collections import Counter


def work():
    rows = []
    for v in VERS:
        y, ref = annotations(v)
        edges = np.r_[0, ref, len(y)]
        pred = dict(np.load(ROOT / f"deliver/v{v}/seconds.npz"))
        cuts = pred["cuts"]
        topic = pred["topic"]
        hit = by_cut(y, ref, cuts)
        matches = {int(ref[i]): int(cuts[j]) for i, j in hit.items()}
        matches[0] = 0
        matches[len(y)] = len(y)
        recorded = np.r_[0, cuts, len(y)]
        for index, (s, e) in enumerate(zip(edges, edges[1:])):
            actual = y[s]
            dur = e - s
            if actual == IDLE or dur > 30:
                continue
            counts = np.bincount(topic[s:e], minlength=NUM)
            labels = np.where(counts == max(counts))[0]
            approx = "、".join(TOPICS[k] for k in labels)
            ok = len(labels) == 1 and labels[0] == actual
            a, b = matches.get(int(s)), matches.get(int(e))
            status = (
                "两端匹配"
                if a is not None and b is not None
                else (
                    "两端均缺" if a is None and b is None else "缺起点" if a is None else "缺终点"
                )
            )
            mid = (s + e) // 2
            pos = np.searchsorted(recorded, mid, side="right") - 1
            anchor = int(recorded[pos])
            finish = int(recorded[pos + 1])
            full = anchor <= s and finish >= e
            rows.append(
                dict(
                    episode=v,
                    index=index + 1,
                    start=int(s),
                    end_exclusive=int(e),
                    seconds=int(dur),
                    target=TOPICS[actual],
                    majority=approx,
                    correct=int(ok),
                    tie=int(len(labels) > 1),
                    good_seconds=int(counts[actual]),
                    edges=status,
                    left_offset="" if a is None else int(a - s),
                    right_offset="" if b is None else int(b - e),
                    center_start=anchor,
                    center_end=finish,
                    center_topic=TOPICS[topic[mid]],
                    center_duration=finish - anchor,
                    enclosed=int(full),
                    inside_longer=int(full and finish - anchor >= dur * 2),
                    center_link=f"/frame/{v}/{mid}.jpg",
                )
            )
    wrong = [a for a in rows if not a["correct"]]

    def stats(data):
        return dict(
            n=len(data),
            boundaries=Counter(r["edges"] for r in data),
            enclosed=sum(r["enclosed"] for r in data),
            inside_twice=sum(r["inside_longer"] for r in data),
            ties=sum(r["tie"] for r in data),
            no_correct_seconds=sum(r["good_seconds"] == 0 for r in data),
            themes=Counter(r["target"] for r in data),
        )

    assert len(rows) == 143 and len(wrong) == 15
    result = dict(all=stats(rows), wrong=stats(wrong), errors=wrong)
    write_csv(ROOT / "diagnostics/short_chapters.csv", rows)
    dump(ROOT / "diagnostics/short_chapters.json", result, True)
    print(result["wrong"])


if __name__ == "__main__":
    work()
