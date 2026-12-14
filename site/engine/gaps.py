"""Find single-character OCR deletions using ordered glyph alignment and repeated observations."""

from shared import *


def propose(word, glyphs):
    n = len(word)
    if len(glyphs) != n + 1 or n < 4:
        return
    A = np.zeros((n, n + 1))
    for i, cc in enumerate(word):
        for j in (i, i + 1):
            for pos, (w, s) in enumerate(glyphs[j]):
                if cc == w:
                    A[i, j] = max(0.0, (s - 0.36) * (2.4 - 0.33 * pos))
    rows = []
    for j, chars in enumerate(glyphs):
        c, score = chars[0]
        diff = score - chars[1][1]
        path = [A[i, i] if i < j else A[i, i + 1] for i in range(n)]
        value = float(sum(path))
        quality = value / n
        rows.append((value, j, c, score, diff))
    rows.sort(reverse=True)
    a, j, c, score, diff = rows[0]
    # Deletion position must agree with both neighbours where possible,
    # with enough independently matched characters on the entire line.
    if a / n < 0.27 or a - rows[1][0] < 0.245:
        return
    if not cjk(c) or c in "亅乛亠亻丨丿丶乀冖丷":
        return
    if score < 0.658 or diff < 0.033:
        return
    return (j, c, score, diff, shorten(a / n))


def fill_gaps(v, rows):
    votes = read(cache / "gap_votes.json")
    holes = read(cache / "gap_topology.json")
    assert holes["source"] == votes["source"]
    candidates = defaultdict(list)
    totals = Counter()
    for key, r in votes["scores"].items():
        ver, t = key.split("/")
        if ver != v:
            continue
        t = int(t)
        source = r["text"]
        if rows[t]["text"] != source:
            continue
        totals[source] += 1
        for pos, info in holes["scores"].get(key, {}).items():
            j = int(pos)
            r["matches"][j] = sorted(
                [[a, round(b - c, 5)] for (a, b), c in zip(r["matches"][j], info["penalty"])],
                key=lambda x: -x[1],
            )
        bit = propose(source, r["matches"])
        if bit is None:
            continue
        j, c, score, lead, match = bit
        candidates[source, j, c].append((t, score, lead, match))
    logs = []
    for (source, j, c), data in candidates.items():
        if len(data) < max(2, 0.55 * totals[source]):
            continue
        if mean([i[1] for i in data]) < 0.70 or mean([i[2] for i in data]) < 0.045:
            continue
        new = source[:j] + c + source[j:]
        logs.append(
            dict(
                source=source,
                recovered=new,
                seconds=[z[0] for z in data],
                index=j,
                letter=c,
                votes=data,
            )
        )
        for t, *_ in data:
            rows[t]["text"] = new
    return logs


if __name__ == "__main__":
    for v in versions:
        logs = fill_gaps(v, read(cache / (v + "_lines.json"))["rows"])
        print(v, len(logs), " ".join(x["recovered"] for x in logs)[:310])
