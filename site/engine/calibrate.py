"""Joint evidence from profile, summon card and glyph shapes. No list of proper names."""

from lines import *
from gaps import fill_gaps
from rapidfuzz.fuzz import ratio

role_re = re.compile(r"^([一-龥·]{0,7}?)(是一?[名位]{1,2}|)([一-龥]{2})属性的[四五]星共鸣者$")
item_re = re.compile(
    r"^(全新[四五]星(?:佩枪|长刃|迅刀|臂铠|音感仪))[\[「]?([一-龥·]{2,10}?)[\]」]?(也?将同步上线)$"
)
banner_re = re.compile(
    r"^(.*?[四五]星共鸣者)[「『\[!‧■]?([一-龥·]{1,8}?)[』」\]]?的(?:活动|联动)唤取"
)


def votes(group, k, high=False):
    tally = defaultdict(list)
    for t, r in group:
        if k < 0 or k >= len(r["matches"]):
            continue
        x, y, *_ = r["matches"][k]
        val = x[1]
        diff = x[1] - y[1]
        if (high and (val < 0.78 or diff < 0.02)) or (not high and (val < 0.62 or diff < 0.026)):
            continue
        if x[0] in "亅乛亠亻" or not cjk(x[0]):
            continue
        tally[x[0]].append((t, val, diff))
    if len(tally) != 1:
        return None
    w = list(tally)[0]
    a = tally[w]
    strength = mean([x[1] for x in a])
    margin = mean([x[2] for x in a])
    if len(a) < 2 or len(a) < 0.6 * len(group):
        return None
    if not high and not (
        strength > 0.70 and margin > 0.045 or strength > 0.65 and margin > 0.035 and len(a) >= 3
    ):
        return None
    return dict(
        ch=w, column=k, frames=[x[0] for x in a], similarity=shorten(strength), lead=shorten(margin)
    )


def review(v):
    rows = read(cache / (v + "_lines.json"))["rows"]
    allvotes = read(cache / "role_votes.json")["scores"]
    topology = read(cache / "topology.json")["scores"]
    groups = []
    for k, r in sorted(allvotes.items(), key=lambda kv: int(kv[0].split("/")[1])):
        if k.split("/")[0] != v:
            continue
        t = int(k.split("/")[1])
        w = r["text"]
        for pos, info in topology.get(k, {}).items():
            j = int(pos)
            r["matches"][j] = sorted(
                [[a, round(b - c, 5)] for (a, b), c in zip(r["matches"][j], info["penalty"])],
                key=lambda x: -x[1],
            )
        if not rows[t] or rows[t]["text"] != w:
            raise ValueError("Glyph source has changed")
        kind = next((j for j, rx in enumerate((role_re, item_re, banner_re)) if rx.search(w)), 3)
        if (
            groups
            and groups[-1][0] == kind
            and t - groups[-1][1][-1][0] <= 2
            and len(groups[-1][1][-1][1]["matches"]) == len(r["matches"])
        ):
            groups[-1][1].append((t, r))
        else:
            groups.append((kind, [(t, r)]))
    banners = []

    def best(group):
        counts = Counter(r["text"] for t, r in group)
        return max(
            group,
            key=lambda item: (
                counts[item[1]["text"]]
                + 1.8 * bool(re.search("是一[名位][一-龥]{2}属性", item[1]["text"]))
                + rows[item[0]]["p"]
                + 0.17 * len(item[1]["text"])
            ),
        )

    for kind, group in groups:
        if kind != 2 or len(group) < 2:
            continue
        t, r = best(group)
        m = banner_re.search(r["text"])
        start = len(m[1])
        glyph = r["matches"]
        if start + 1 >= len(glyph):
            continue
        end = next(
            (
                k
                for k in range(start + 1, min(start + 11, len(glyph)))
                if sum(z["matches"][k][0][0] == "的" for _, z in group) >= 2
            ),
            None,
        )
        if end is None and r["text"].endswith("的活动唤取"):
            end = len(glyph) - len("的活动唤取")
        if not end or end <= start:
            continue
        left = (
            glyph[start][0][0] in "「『"
            or r["text"][start] in "[「!『"
            or end - start - len(m[2]) >= 2
            or glyph[end - 1][0][0] in "亅」』"
        )
        start += int(left)
        end -= int(left)
        if not 1 <= end - start <= 7:
            continue
        pc = m[2]
        n = end - start
        if "·" in pc:
            continue
        candidates = Counter(p[1]["text"] for p in group)
        matches = [votes(group, k, True) or votes(group, k) for k in range(start, end)]
        raw = pc
        if len(raw) > n and raw[0] in "一丨":
            raw = raw[-n:]
        if len(raw) > n and raw[-1] in "了厂":
            raw = raw[:n]
        if (
            all(p and p["similarity"] > 0.70 for p in matches)
            and sum(1 for m in matches if m["ch"] in raw) > 0
        ):
            name = "".join(
                p["ch"] if p["ch"] in raw or p["similarity"] > 0.78 or j >= len(raw) else raw[j]
                for j, p in enumerate(matches)
            )
        elif len(raw) == n:
            name = "".join(
                g["ch"] if g and g["similarity"] > 0.78 and g["lead"] > 0.020 else c
                for g, c in zip(matches, raw)
            )
        elif matches and all(matches) and min(p["similarity"] for p in matches) >= 0.70:
            name = "".join(i["ch"] for i in matches)
        else:
            continue
        if name != pc and not (
            ratio(name, pc) >= 48 or len(pc) == len(name) == 2 and pc[-1] == name[-1]
        ):
            continue
        if name != pc and not any(x and x["similarity"] > 0.77 for x in matches):
            continue
        if name != pc and len(name) < len(pc) and sum(1 for x in matches if x) < len(matches):
            continue
        if name != pc and not all(
            any(x and x["ch"] == c and x["similarity"] > 0.76 for x in matches)
            for c in name
            if c not in pc
        ):
            continue
        if name == pc and not any(matches):
            continue
        banners.append(dict(name=name, raw=pc, votes=matches, seconds=[t for t, r in group]))
        if name != pc:
            for tt, item in group:
                mm = banner_re.search(item["text"])
                if not mm or ratio(mm[2], pc) < 35:
                    continue
                rows[tt]["text"] = (
                    mm[1] + "「" + name + "」" + mm[0][-5:] + item["text"][mm.end() :]
                )
    corrections = [
        dict(
            t=t,
            source=allvotes[v + "/" + str(t)]["text"],
            recovered=rows[t]["text"],
            seconds=b["seconds"],
        )
        for b in banners
        for t in b["seconds"]
        if rows[t]["text"] != allvotes[v + "/" + str(t)]["text"]
    ]
    declarations = []
    for kind, group in groups:
        if kind >= 2 or len(group) < 2:
            continue
        t, r = best(group)
        w = r["text"]
        cells = len(r["matches"])
        support = [t for t, z in group]
        if kind == 0:
            m = role_re.search(w)
            old = m[1]
            val = m[3]
            if m[2]:
                n = cells - len("是一名") - len(val) - len("属性的五星共鸣者")
            else:
                n = 0
            label = old
            if n >= 1 and abs(n - len(old)) <= 1 and "·" not in old:
                other = [
                    b
                    for b in banners
                    if len(b["name"]) == n and (b["raw"] == old or (old and old in b["name"]))
                ]
                if len(other) == 1:
                    label = other[0]["name"]
                elif n == len(old):
                    capture = [m1[1] for _, r1 in group if (m1 := role_re.search(r1["text"]))]
                    if len(set(capture)) > 1 or rows[t]["p"] < 0.94:
                        ch = list(old)
                        for j, c in enumerate(ch):
                            p = votes(group, j)
                            if (
                                p
                                and p["ch"] != c
                                and any(len(k) != n or k[j] != c for k in capture)
                            ):
                                ch[j] = p["ch"]
                        label = "".join(ch)
            attr = list(val)
            for j, c in enumerate(attr):
                bit = votes(group, cells - len("属性的五星共鸣者") - len(val) + j, True)
                if bit and bit["lead"] >= 0.06 and bit["ch"] != c:
                    attr[j] = bit["ch"]
            mod = label + m[2] + "".join(attr) + w[m.end(3) :]
            if not m[2]:
                prev = next(
                    (
                        row
                        for row in rows[max(t - 4, 0) : t][::-1]
                        if row and re.fullmatch(r"[一-龥·]{1,7}是一[名位]", row["text"])
                    ),
                    None,
                )
                if prev:
                    label = prev["text"][:-3]
            if label:
                declarations.append(dict(type="角色", name=label, t=t, seconds=support))
        else:
            m = item_re.search(w)
            label = old = m[2]
            n = cells - len(m[1]) - len(m[3]) - 2
            if n == len(old) + 1:
                candidate = [votes(group, len(m[1]) + 1 + j) for j in range(n)]
                z = "".join(x["ch"] if x else "?" for x in candidate)
                if "?" not in z and old in z:
                    label = z
            mod = m[1] + "「" + label + "」" + m[3]
            declarations.append(dict(type="武器", name=label, t=t, seconds=support))
        for tt, tg in group:
            if ratio(tg["text"], mod) < 76:
                continue
            if tg["text"] != mod:
                corrections.append(dict(t=tt, source=tg["text"], recovered=mod, seconds=support))
                rows[tt]["text"] = mod
    gaps = fill_gaps(v, rows)
    return rows, dict(
        corrections=corrections, declarations=declarations, banners=banners, insertions=gaps
    )


if __name__ == "__main__":
    for v in versions:
        rows, a = review(v)
        print(
            v,
            [x["name"] for x in a["declarations"]],
            sorted({z["recovered"] for z in a["corrections"]}),
        )
