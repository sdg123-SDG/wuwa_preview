from stories import *
from motion import diverse_score

ART = {"剧情与世界观", "新共鸣者与武器", "主线任务与新区域", "服饰外观"}


def visual_rank(q, t, V, M):
    z = V[t]
    m = M[t]
    art = q["topic"] in ART
    safe = math.exp(-z["coverage"] * 14 - z["center"] * 31)
    ui = bounded((z["edge"] - 0.32) / 2.2 + z["center_size"] * 0.08)
    cinema = bounded(z["bar"] / 0.33) * (0.74 + 0.26 * z["sequence_bar"])
    studio = max(bounded((11 - z["anchor"]) / 7), bounded(math.log1p(z["repeated"]) / 4.8))
    motion = bounded((z["adj_best"] - 7) / 15)
    cut = bounded((z["adj_worst"] - 15) / 18)
    transition = bounded(0.64 * motion + 0.26 * cut + 0.45 * motion * z["edit"])
    rich = bounded(z["rich"] * 1.9)
    mass = bounded((z["mass"] - 0.40) * 5)
    composition = 0.40 * mass + 0.3 * z["focus"] + 0.30 * rich
    quality = 0.44 * z["quality"] + 0.25 * z["contrast"] + 0.17 * z["sharp"] + 0.14 * z["exposure"]
    hero = (
        0.31 * quality
        + 0.18 * composition
        + 0.16 * safe
        + 0.14 * cinema
        + 0.075 * art
        + 0.08 * z["priority"]
        + 0.055 * m["topic_p"]
        - 0.12 * transition
        - 0.26 * studio
        - 0.12 * ui
        - 0.11 * m["review"]
        - 0.2 * bounded(z["center"] * 6)
    )
    tile = (
        0.30 * quality
        + 0.13 * composition
        + 0.13 * safe
        + 0.05 * cinema
        + 0.21 * z["priority"]
        + 0.12 * m["topic_p"]
        + 0.06 * art
        - 0.12 * transition
        - 0.23 * studio
        - 0.08 * ui
        - 0.11 * m["review"]
        - 0.09 * bounded(z["center"] * 6)
    )
    z.update(
        {
            k: shorten(v)
            for k, v in dict(
                hero=hero,
                tile=tile,
                ui=ui,
                cinema=cinema,
                transition=transition,
                studio=studio,
                safe=safe,
                composition=composition,
            ).items()
        }
    )


def redundant(t, ts, F):
    return max([diverse_score(F[t], F[s]) for s in ts] + [0])


def covers(live, V, F, M):
    for q in live:
        for t in q["frames"]:
            visual_rank(q, t, V, M)
    hero = []
    chap = set()
    used = []
    logs = []
    for i in range(3):
        choices = []
        for q in live:
            if q["id"] in chap:
                continue
            for t in q["frames"]:
                value = V[t]["hero"] - 0.14 * redundant(t, hero, F) - 0.028 * used.count(q["topic"])
                choices.append([shorten(value), t, q["id"]])
        choices.sort(key=lambda row: (-row[0], row[1]))
        logs.append(choices)
        _, t, j = choices[0]
        hero.append(t)
        chap.add(j)
        used.append(next(q["topic"] for q in live if q["id"] == j))
    return hero, logs


def unpack(v):
    Q = read(cache / (v + "_text.json"))["Q"]
    _, B, M, d = source(v)
    V, F, h = load(cache / (v + "_vision.pkl"))
    assert d == h
    live = [q for q in Q if q["topic"] not in EXCLUDE]
    return live, V, F, M, B


# Rarity of a page tag is of little use without support from the voiceover subtitles.
def evid(q, lines):
    title = q["title"]
    topic = q["topic"]
    named = title != topic
    qs = [s for s in q["sentences"] if coherent(s["text"], True)]
    article = min(1.0, max([s["score"] for s in qs] + [0]))
    links = [f for f in q["facts"] if f["name"] in title]
    printed = max([f["score"] for f in links] + [0])
    text = bare(title)
    times = sum(text in bare(x["text"]) for x in lines)
    quoted = any(title in QUOTES.findall(s["text"]) for s in lines)
    specificity = named and (quoted or times > 0 or q.get("declared") is not None)
    top = any(
        re.search(
            "(?:任务|上线|登场|全新|活动|上架|版本|新角色|[四五]星|玩法|挑战|唤取)", s["text"]
        )
        and text in bare(s["text"])
        for s in lines
    )
    if len(text) == 1 and not q.get("declared"):
        specificity = False
    typ = q.get("declared", "")
    flags = dict(printed=printed, mentions=times, quoted=quoted, structured=top, article=article)
    val = (
        0.18 * q["name_score"]
        + 0.14 * article
        + 0.15 * printed
        + 0.12 * specificity
        + 0.10 * top
        + 0.10 * bounded(math.log1p(times) / 1.45)
        + 0.07 * quoted
        + 0.05 * bounded(math.log1p(q["end"] - q["start"]) / 5)
    )
    val += 0.21 * (typ == "角色") - 0.035 * (typ == "武器") + 0.03 * (topic in ART)
    val -= 0.19 * (topic == "联动周边") + 0.085 * (topic in ("系统优化", "唤取安排"))
    val -= 0.16 * (len(title) > 11) + 0.11 * (not named) + 0.12 * (not specificity)
    if topic in ("版本活动", "探索玩法与系统") and any(title in z["text"] for z in qs):
        val += 0.10
    if topic == "版本活动" and not any(
        re.search("活动|挑战|玩法|参与|登场", x["text"]) and title in x["text"] for x in lines
    ):
        val -= 0.085
    return val, flags


def select_slots(live, V, F, M, sub, hero):
    tiles = []
    used = []
    used_sec = []
    log = []
    score = {}
    checks = {}
    pics = {}
    for q in live:
        j = q["id"]
        score[j], checks[j] = evid(q, tracks(q, sub))
        if q["topic"] in ("主线任务与新区域", "剧情与世界观") and any(
            re.search("([章幕]|任务).{0,18}[0-9]月[0-9]+日", s["text"]) for s in q["sentences"]
        ):
            score[j] += 0.12
        for t in q["frames"]:
            aligned = max(
                [
                    f["score"] * bounded(1 - min(abs(f["t"] - t), 12) / 12)
                    for f in q["facts"]
                    if f["name"] == q["title"]
                ]
                + [0.0]
            )
            pics[t] = 0.9 * V[t]["tile"] + 0.06 * aligned + 0.04 * min(1.0, M[t]["topic_p"])
    # Pool evidence for *the same title* across chapters of a topic, with a
    # strict same-chapter constraint between the linked chapter and its photo.
    for q in live:
        j = q["id"]
        matching = [qq for qq in live if qq["topic"] == q["topic"] and qq["title"] == q["title"]]
        if q["title"] == q["topic"]:
            continue
        value = max(score[qq["id"]] for qq in matching)
        if any(qq.get("declared") == "角色" for qq in matching):
            value = max(value, 1.10)
        score[j] = 0.07 * score[j] + 0.93 * value
        for t in q["frames"]:
            z = V[t]
            if q["topic"] == "新共鸣者与武器":
                pics[t] += (
                    0.105
                    * (
                        not q.get("declared")
                        and q["name_score"] >= 0.68
                        and q["title"] != q["topic"]
                    )
                    + 0.13 * z["cinema"]
                    - 0.05 * z["ui"]
                    + 0.09 * z["safe"]
                )
            if q["topic"] == "服饰外观":
                pics[t] += 0.24 * (1 - z["ui"]) + 0.12 * z["cinema"]
        if q["topic"] == "服饰外观":
            if any(
                q["title"] in QUOTES.findall(s["text"])
                for qq in live
                if qq["topic"] == q["topic"]
                for s in qq["sentences"]
            ):
                score[j] += 0.23
            elif not any(q["title"] in s["text"] for s in q["sentences"]):
                score[j] -= 0.035
    for step in range(4):
        rows = []
        for q in live:
            j = q["id"]
            if j in used or any(h["title"] == q["title"] for h in tiles):
                continue
            for t in q["frames"]:
                value = 0.59 * score[j] + 0.41 * pics[t]
                value -= (
                    0.29 * (t in hero)
                    + 0.14 * bounded((redundant(t, hero, F) - 0.47) / 0.33)
                    + 0.16 * redundant(t, used_sec, F)
                    + 0.30 * (q["topic"] in [h["kind"] for h in tiles])
                )
                value -= 0.11 * max([similar(q["title"], h["title"]) for h in tiles] + [0])
                rows.append((shorten(value), t, j))
        rows.sort(key=lambda a: (-a[0], a[1]))
        log.append(rows)
        if not rows:
            break
        value, t, j = rows[0]
        q = next(q for q in live if q["id"] == j)
        tiles.append(
            dict(
                id=j,
                second=t,
                kind=q["topic"] if q["title"] != q["topic"] else "第 " + str(j) + " 章",
                title=q["title"],
                score=value,
            )
        )
        used.append(j)
        used_sec.append(t)
    tiles.sort(key=lambda h: h["id"])
    return tiles, dict(
        tile_rounds=log,
        merit={k: shorten(v) for k, v in score.items()},
        support=checks,
        pictures={t: shorten(v) for t, v in pics.items()},
    )


def select_summary(live, V, F, M, tiles, detail, hero):
    summary = []
    trace = {}
    all_text = []
    used = hero + [h["second"] for h in tiles]
    for label in dict.fromkeys(q["topic"] for q in live):
        group = [q for q in live if q["topic"] == label]
        cand = [(q, s, fit_line(q, s)) for q in group for s in q["sentences"]]
        n = min(3, math.ceil(math.sqrt(len(group))))
        selected = []
        chap = set()
        log = []
        while len(selected) < n:
            pts = []
            for q, z, merit in cand:
                if z in selected:
                    continue
                same = max([similar(z["text"], w["text"]) for w in all_text] + [0])
                value = merit - (0.28 if selected else 0.075) * same - 0.14 * (q["id"] in chap)
                if same > 0.73 and not z.get("profile"):
                    continue
                pts.append((shorten(value), q["id"], z))
            if not pts:
                break
            pts.sort(key=lambda p: (-p[0], p[2]["t"]))
            log.append([(s, j, z["t"]) for s, j, z in pts])
            score, j, z = pts[0]
            if score < 0.59:
                break
            selected.append(z)
            chap.add(j)
            all_text.append(z)
        selected.sort(key=lambda s: s["t"])
        # Show separately clickable evidence for complete names, never generic presentation language.
        tags = []
        refs = []
        for q in group:
            for f in q["facts"]:
                title = f["name"]
                yes = f["echo"] > 0.8
                strength = (
                    f["score"]
                    + 0.09 * (q["id"] in chap)
                    + 0.11 * yes
                    + 0.08 * (title == q["title"])
                )
                if f["text"].endswith(" UP"):
                    strength += 0.12
                tagged = any(title in z["text"] for z in selected)
                strong = f["support"] >= 12 and f["fit"] and f["score"] >= 0.55
                if (
                    not yes
                    and not f["text"].endswith(" UP")
                    and not (
                        strong
                        and label
                        in (
                            "主线任务与新区域",
                            "版本活动",
                            "探索玩法与系统",
                            "新共鸣者与武器",
                            "服饰外观",
                        )
                    )
                ):
                    continue
                if label == "剧情与世界观" and not tagged:
                    continue
                if label == "主线任务与新区域" and len(title) <= 3 and not yes:
                    continue
                if (
                    re.search(
                        "^第.{1,4}章第.{1,4}幕|涂$|休闲$|^[一二三四五]星|^名称|^潮汐续闻$|^饰品系统$|套装$|^移动端$|^游戏$|^攻略站$|^剧情$|礼盒$|操作$|声$|^全新|^更新|^角色技能|下载$|^新角色|^活动内",
                        title,
                    )
                    and not tagged
                ):
                    continue
                if label == "联动周边" and not tagged and f["echo"] < 1.0:
                    continue
                if (
                    label == "新共鸣者与武器"
                    and title not in {a["title"] for a in group}
                    or (
                        label == "新共鸣者与武器"
                        and len(title) == 2
                        and title in ("迅刀", "臂铠", "佩枪", "长刃")
                    )
                ):
                    continue
                if label == "服饰外观" and f["type"] not in ("服饰", "画面文字") and not tagged:
                    continue
                if (
                    label == "唤取安排"
                    and any(k["text"].endswith(" UP") for a in group for k in a["facts"])
                    and not f["text"].endswith(" UP")
                ):
                    continue
                if (
                    label == "联动周边"
                    and selected
                    and not (
                        tagged or any(echo_name(title, [bare(z["text"])]) >= 0.90 for z in selected)
                    )
                ):
                    continue
                if label == "系统优化" and not any(title in s["text"] for s in selected):
                    continue
                if (
                    label == "新共鸣者与武器"
                    and not any(title in s["text"] for s in selected)
                    and not q.get("declared")
                ):
                    continue
                if f["type"] == "奖励" and label != "版本活动":
                    continue
                if not yes and f["score"] < 0.55:
                    continue
                refs.append((shorten(strength), q["id"], f))
        chosen = set()
        for _, j, f in sorted(refs, key=lambda z: (-z[0], z[2]["t"])):
            if len(tags) >= (6 if label == "唤取安排" else 4):
                break
            if any(
                similar(f["name"], z["name"]) >= 0.70
                or f["name"] in z["name"]
                or z["name"] in f["name"]
                for z in tags
            ):
                continue
            tags.append(f)
            chosen.add(j)
        tags.sort(key=lambda f: f["t"])
        trace[label] = dict(text_rounds=log, proofs=[[s, j, f["text"]] for s, j, f in refs])
        if not selected and not tags:
            continue
        candidates = []
        for q in group:
            j = q["id"]
            if j not in (chosen | chap):
                continue
            for t in q["frames"]:
                value = (
                    0.71 * detail["pictures"][t]
                    + 0.10 * detail["merit"][j]
                    + 0.13 * (j in chap)
                    + 0.06 * (j in chosen)
                )
                value -= 0.115 * (t in used) + 0.05 * redundant(t, used, F)
                candidates.append((shorten(value), t, j))
        candidates.sort(key=lambda z: (-z[0], z[1]))
        value, t, j = candidates[0]
        used.append(t)
        trace[label]["images"] = candidates
        summary.append(dict(topic=label, chapter=j, pic=t, sentences=selected, facts=tags))
    return summary, trace


def build(v, Q, V, F, M):
    live = [q for q in Q if q["topic"] not in EXCLUDE]
    sub, _ = review(v)
    hero, hlog = covers(live, V, F, M)
    tiles, tlog = select_slots(live, V, F, M, sub, hero)
    rows, rlog = select_summary(live, V, F, M, tiles, tlog, hero)
    return hero, tiles, rows, dict(hero_rounds=hlog, features=tlog, summary=rlog)


def preview(v):
    L, V, F, M, B = unpack(v)
    hero, tiles, summary, audit = build(v, L, V, F, M)
    save(cache / (v + "_demo.json"), dict(hero=hero, features=tiles, rows=summary, audit=audit))
    return (v, hero, [t["title"] for t in tiles], len(summary))


if __name__ == "__main__":
    print(parallel(preview, n=5))
