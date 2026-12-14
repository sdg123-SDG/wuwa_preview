"""Align split labels by position, then check the full title in the subtitle track."""

from shared import *


def banner_tags(q, stats, ls, tags, profiles):
    lines = defaultdict(list)
    observed = []
    for line in ls:
        w = line["text"]
        for m in re.finditer(
            r"[四五]星共鸣者[「\[·■!‧]?([一-龥·]{1,7}?)[」\]]?的(?:活动|联动)唤取", w
        ):
            cap = m[1]
            if cap and not cap.startswith("的"):
                observed.append((cap, line))
    for t, bs in stats:
        for b in bs:
            w = b["w"].strip("!！*#·")
            x, y, r, u = b["box"]
            if b["p"] < 0.65 or not re.search(r"UP$", w, re.I) or not 460 < y < 651 or x > 680:
                continue
            prefix = w[:-2].strip("·!！、 ")
            source = b
            certain = False
            if not prefix:
                neighbor = [
                    z
                    for z in bs
                    if -0.6 * (u - y) < x - z["box"][2] < 1.6 * (u - y)
                    and abs(z["box"][1] - y) < (u - y) * 0.5
                    and re.fullmatch(r"[一-龥·]{1,7}", z["w"])
                    and z["p"] > 0.55
                ]
                if neighbor:
                    source = max(neighbor, key=lambda z: z["p"])
                    prefix = source["w"]
            if len(prefix) > 7 or prefix and not re.fullmatch("[一-龥·]{1,7}", prefix):
                continue
            close = [(n, p) for n, p in observed if p["t"] - 3 <= t <= p["end"] + 3]
            close.sort(key=lambda z: (-sim(z[0], prefix), abs(t - z[1]["t"])))
            refs = [[t, b["index"]]]
            if source != b:
                refs.append([t, source["index"]])
            if close:
                name, line = close[0]
                if (
                    not prefix
                    and len(close) == 1
                    or prefix == name
                    or len(prefix) >= 1
                    and prefix in name
                    and len(name) - len(prefix) <= 1
                    or len(prefix) > 1
                    and sim(name, prefix) >= 0.66
                    or len(close) == 1
                    and len(prefix) == len(name) == 2
                    and sim(name, prefix) >= 0.5
                ):
                    prefix = name
                    certain = True
                    refs += line["keys"]
            if not prefix:
                continue
            if not certain:
                certain = any(n == prefix for n, l in observed)
            mapped = [
                z
                for z in profiles
                if z["type"] == "角色"
                and (prefix in z["name"] or len(prefix) >= 2 and sim(prefix, z["name"]) >= 0.64)
            ]
            if len(mapped) == 1 and (certain or mapped[0]["name"] == prefix):
                z = mapped[0]
                if (
                    z["name"] == prefix
                    or (len(prefix) >= 2 or len(z["name"]) == 2)
                    and len(z["name"]) - len(prefix) <= 1
                ):
                    prefix = z["name"]
                    certain = True
            if len(prefix) < 2 and not certain:
                continue
            lines[prefix].append((t, source["index"], certain, min(source["p"], b["p"]), refs))
    out = []
    for name, ev in lines.items():
        n = len(ev)
        yes = sum(e[2] for e in ev)
        if n < 2 or yes == 0 and (n < 4 or mean([e[3] for e in ev]) < 0.94):
            continue
        t, block, c, p, refs = max(ev, key=lambda e: (e[2], e[0] in q["frames"], e[3]))
        if not yes and any(
            k != name and sim(k, name) > 0.55 and any(e[2] for e in z) for k, z in lines.items()
        ):
            continue
        out.append(
            dict(
                text=name + " UP",
                name=name,
                t=t,
                block=block,
                echo=1.0 if yes else 0.0,
                support=n,
                span=[ev[0][0], ev[-1][0]],
                fit=True,
                type="卡池",
                score=shorten(0.66 + 0.12 * bool(yes) + 0.10 * bounded(n / 7) + 0.07 * p),
                source=refs,
            )
        )
    if out:
        return sorted(out, key=lambda f: f["t"])[:5]
    # Never treat individual typographic fragments from the banner art as names.
    return [
        f
        for f in tags
        if f["text"].endswith(" UP")
        or f["echo"] >= 0.9
        and (
            "唤取" in f["text"]
            or "赠礼" in f["text"]
            or any(f["name"] in QUOTES.findall(z["text"]) for z in ls)
        )
    ]
