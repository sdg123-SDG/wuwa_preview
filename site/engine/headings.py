from shared import *
from datetime import datetime
from rapidfuzz.fuzz import ratio


def tidy_title(s):
    s = text(s).strip(' .!?.,“”"「『』」《》【】[]()·—_?、')
    return s.replace(",", "，")


def similar(a, b):
    return ratio(bare(a), bare(b)) * 0.01


def joined_titles(B):
    # Each position and burst votes at most once in each interval.
    words = defaultdict(dict)
    for t, bs in enumerate(B):
        title = []
        for x in bs:
            w = tidy_title(x["w"])
            if (
                x["k"] != "版本名"
                or x["layout"] == "字幕候选"
                or not 3 <= cjk(w) <= 14
                or x["p"] < 0.60
                or re.search(r"[0-9]|版本|活动|https", w)
            ):
                continue
            x0, y, x1, b = x["box"]
            title.append((y, x0, w, x))
            words[w][t] = (x["p"] * x["conf"], [x["index"]])
        for (_, _, s, x), (_, _, w, z) in zip(
            sorted(title, key=lambda a: a[:2]), sorted(title, key=lambda a: a[:2])[1:]
        ):
            x0, y, x1, b = x["box"]
            l, u, r, h = z["box"]
            if len(s + w) > 16 or s == w or min(len(s), len(w)) < 3:
                continue
            if 0 < u - y < (b - y) * 2 and abs(x1 + x0 - l - r) < 0.5 * max(x1 - x0, r - l):
                words[s + "，" + w][t] = (min(x["p"], z["p"]), [x["index"], z["index"]])
    ans = []
    for w, occ in words.items():
        buckets = {}
        for t, (p, ids) in occ.items():
            buckets[t // 45] = max(buckets.get(t // 45, 0.0), p)
        if len(occ) < 3:
            continue
        best = max(occ, key=lambda t: occ[t][0])
        worth = (
            math.log1p(sum(buckets.values()))
            + 0.28 * math.log1p(min(50, len(occ)))
            + 0.85 * (len(occ[best][1]) == 2)
        )
        ans.append(dict(text=w, t=best, source=occ[best][1], votes=len(occ), score=shorten(worth)))
    return sorted(ans, key=lambda a: -a["score"])


def episode_title(v, B, reads):
    labels = joined_titles(B)[:18]
    options = defaultdict(list)
    for tag, r in reads.items():
        if r["kind"] != "pv":
            continue
        t = r["t"]
        block = r["block"]
        context = " ".join(
            x["w"] for bs in B[max(0, t - 6) : t + 1] for x in bs if x["layout"] == "字幕候选"
        )
        anchor = bool(re.search(re.escape(v) + r"版本PV", context, re.I))
        if not anchor:
            continue
        options_t = Counter()
        for w, p in [[r["word"], r["prior"]]] + r["variants"]:
            m = re.search(r"版本(?:的版本)?PV(.*)$", w, re.I)
            if not m and "PV" in w.upper():
                continue
            s = tidy_title(m[1] if m else w)
            if not 3 <= cjk(s) <= 14 or p < 0.60 or re.search(r"[^一-龥，·]", s):
                continue
            if (
                not m
                and not re.search(r"[「」『』《》【】]", w)
                and not any(similar(s, l["text"]) > 0.55 for l in labels)
            ):
                continue
            if re.search("^[中的]|[吧吗呢]$", s):
                continue
            options_t[s] += float(p) ** 3
        total = sum(options_t.values())
        for w, val in options_t.items():
            options[w].append((tag, val / total))
    rank = []
    for w, items in options.items():
        matching = max([similar(w, a["text"]) for a in labels] + [0.0])
        mass = sum(val for key, val in items)
        score = mass + 0.77 * matching + 0.18 * min(4, len(items))
        if mass >= 0.50 and (matching > 0.45 or mass >= 1.5):
            rank.append(
                dict(
                    text=w,
                    score=shorten(score),
                    tags=[t for t, p in items],
                    mass=shorten(mass),
                    agreement=shorten(matching),
                )
            )
    rank.sort(key=lambda a: -a["score"])
    edits = []
    title = rank[0]["text"] if rank else (labels[0]["text"] if labels else v + " 版本前瞻")
    # Only when isolated recognition is uncertain AND independent template
    # comparison wins decisively on multiple seconds of the same track.
    glyph = read(cache / (v + "_glyph.json"))
    bank = read(cache / "font_votes.json")["scores"]
    if rank:
        out = list(title)
        idx = -1
        for j, c in enumerate(title):
            if not cjk(c):
                continue
            idx += 1
            hits = Counter()
            for tag in rank[0]["tags"]:
                rec = glyph.get(tag)
                if not rec or len(rec["votes"]) != cjk(title):
                    continue
                vs = rec["votes"][idx]
                if vs.get(c, 0.0) > 17.0:
                    continue
                key = f"{v}/{tag}/{idx}"
                top = bank.get(key, [])
                if len(top) < 2 or top[0][1] < 0.69 or top[0][1] - top[1][1] < 0.09:
                    continue
                hits[top[0][0]] += 1
            if hits and hits.most_common(1)[0][1] >= 2 and len(hits) == 1:
                new = hits.most_common(1)[0][0]
                if new != c:
                    out[j] = new
                    edits.append(dict(j=j, original=c, value=new, n=hits[new]))
        title = "".join(out)
    return title, dict(intro=rank[:8], screen=labels[:6], corrections=edits)


def voucher(q, B, reads):
    # Require the deadline to be present. The deadline itself often falls
    # inside the subtitle strip. Use position-independent extraction.
    valid = defaultdict(dict)
    items = defaultdict(dict)
    for t in range(q["start"], q["end"]):
        if not any("有效期" in x["w"] for x in B[t]):
            continue
        for x in B[t]:
            w = x["w"]
            p = x["p"]
            k = x["k"]
            i = x["index"]
            if p < 0.76:
                continue
            if (
                k == "兑换码"
                and x["box"][3] - x["box"][1] >= 0.07 * 720
                and re.fullmatch("[A-Z0-9]{6,22}", w)
            ):
                valid[w][t] = (i, p)
            if re.fullmatch(r"有效期至(?:20)?\d\d[年/-]\d{1,2}[月/-]\d{1,2}日?", w):
                left, y, right, bot = x["box"]
                height = bot - y
                for f in B[t]:
                    a, c, e, g = f["box"]
                    if (
                        abs(c - y) < 0.45 * height
                        and abs(a - right) < height
                        and f["p"] > 0.86
                        and re.fullmatch(r"\d{2}:\d{2}", f["w"])
                    ):
                        w += f["w"]
                        break
            m = re.search(
                r"(?:有效期至?)((?:20)?\d\d)[年/.-](\d{1,2})[月/.-](\d{1,2})日?(\d\d):(\d\d)$", w
            )
            if m:
                y, mo, d, h, mi = map(int, m.groups())
                if y < 100:
                    y += 2000
                try:
                    dt = datetime(y, mo, d, h, mi)
                except ValueError:
                    continue
                items["日期", dt.strftime("有效期至%Y年%m月%d日 %H:%M")][t] = (i, p)
            if (
                k in ("奖励", "奖励名称")
                and p > 0.88
                and re.fullmatch(r"[一-龥]{2,12}[IVX]{0,4}[*x×]\d{1,6}", w)
            ):
                items["奖励", re.sub("[x*]", "×", w)][t] = (i, p)
    if not valid:
        return [], {}
    score = Counter()
    support = defaultdict(dict)
    for code, occur in valid.items():
        for t, (i, p) in occur.items():
            anchor = reads.get(f"{t}/{i}", {})
            variants = [
                u
                for u, c in anchor.get("variants", [])
                if re.fullmatch("[A-Z0-9]{6,22}", u) and c > 0.87
            ]
            if variants:
                for z, count in Counter(variants).items():
                    if z not in valid:
                        continue
                    score[z] += count / len(variants)
                    if count >= len(variants) * 0.66:
                        support[z][t] = i

    def make(typ, txt, z, conf):
        t = max(z, key=lambda t: (t in q["frames"], z[t][1], -t))
        return dict(type=typ, text=txt, block=z[t][0], t=t, score=shorten(conf), support=len(z))

    key = max(valid, key=lambda w: len(valid[w]))
    share = len(valid[key]) / sum(len(q) for q in valid.values())
    multi = False
    if score:
        alt = score.most_common(1)[0][0]
        share2 = score[alt] / sum(score.values())
        if share2 >= 0.8 and len(support[alt]) >= 4 and len(valid[alt]) >= 2:
            multi = True
            key = alt
            share = share2
    trace = {
        "winner": key,
        "share": share,
        "reread": dict(score),
        "raw": {k: len(z) for k, z in valid.items()},
        "second_pass": multi,
    }
    if share < 0.78 or (not multi and len(valid[key]) < 4):
        return [], trace
    facts = [make("兑换码", key, valid[key], share)]
    for typ in ("奖励", "日期"):
        for f, w in sorted(items, key=lambda x: -len(items[x])):
            z = items[f, w]
            if typ != f or len(z) < 3 or len(set(z) & set(valid[key])) < 2:
                continue
            if f == "日期" and any(x["type"] == f for x in facts):
                continue
            if any(similar(x["text"], w) > 0.80 for x in facts):
                continue
            facts.append(make(f, w, z, mean([c for i, c in z.values()])))
    return facts, trace
