"""Public image pages. Links target only original project frames. Human and machine outputs stay explicitly distinguished."""

from reportbase3 import *


def gallery():
    p = [
        """**从期号或主题开始浏览。** 章名采用实验二的 13 类主题。每行的速览与备选合在一起，是同一章排在前三的原图。点击时间即可查看对应帧。表中图片按排名排列，章节按时间排列。""",
        """这里采用实验三的文字加权分配，再对每章已经展示的图片排序。九期 507 章，每章 1 至 3 张，共 1,014 张速览与 507 张备选。保留首图，分配后续位置。标有“复核”的章仍有配图，模型仅建议人工判断是否需要。""",
        """文字摘录来自入选图的 OpenOCR 和实验一的类别预测。摘录可有误字、漏字和误分类，引用时请核对原图。“—”表示没有符合摘要规则的片段。交互筛选页在服务器项目的 research/keyframes_20261212/ordered/index.html，需保持同项目原图的相对路径。""",
    ]
    for v in VERS:
        rows = read(ROOT / f"ordered/v{v}/chapters.json")
        notes = sum(r["review_no_picture"] for r in rows)
        p.append(f"## {v} 期　{len(rows)} 章，{2 * len(rows)} 张速览，{notes} 章建议复核")
        records = []
        for r in rows:
            txt = []
            for a in r["images"]:
                if a["selected"] and a["preview_word"]:
                    text = clean(a["preview_type"] + " · " + a["preview_word"], 28)
                    if text not in txt:
                        txt.append(text)
            tag = r["topic"] + ("（复核）" if r["review_no_picture"] else "")
            records.append(
                (
                    r["index"],
                    r["time"],
                    tag,
                    times(v, r["seconds"]),
                    times(v, r["backup_seconds"]),
                    "　/　".join(txt) or "—",
                )
            )
        p.append(table(["章", "时间", "预测主题", "速览原图", "备选原图", "机器摘录"], records))
    doc("gallery", "九期章节速览与 1,521 张原图", p)


def errors():
    a = t("analysis/automatic.json")
    m = t("analysis/misses.json")
    ref = readcsv(ROOT / "tables/analysis/cases.csv")
    left = readcsv(ROOT / "tables/analysis/review.csv")
    details = readcsv(ROOT / "tables/analysis/misses.csv")
    index = {(r["v"], r["j"]): r for r in details}
    reasons = {"miss": "排序漏选", "outside": "匹配章的候选缺失", "unmatched": "章界未匹配"}
    p = [
        """在 420 个有人工选图的章节上，按区间交并比至少 0.5 一对一配对。以下追踪每个参考章能否在对应自动章的前三张中找到至少一张人工选图。全片精确命中另按整期秒数核对，因此落在相邻自动章的图可能在全片命中，但在这里仍显示为未命中。""",
        table(
            ["按参考章统计", "章节数", "判定"],
            [
                ("至少命中一张", a["reason"]["hit"], "同一秒出现在对应自动章的前三张"),
                ("排序漏选", a["reason"]["miss"], "对应章的候选里有人工选图，前三张未选中"),
                ("候选缺失", a["reason"]["outside"], "有匹配的自动章，该章候选中没有对应人工选图"),
                ("章界未匹配", a["reason"]["unmatched"], "没有符合条件的自动章，计零分"),
            ],
        ),
        f"""在 {m["n"]} 个排序漏选章中，按去重前第一张人工选图的排名，前 3 有 {m["stages"]["1–3"]} 章，第 4 至 6 有 {m["stages"]["4–6"]} 章，第 7 至 10 有 {m["stages"]["7–10"]} 章，第 11 以后有 {m["stages"]["11+"]} 章。{m["multi"]} 章有多张人工选图。{m["similar"]} 章里能找到哈希汉明距离至多 6 的相似图，其中 {m["nearby"]} 章还相差不超过两秒。相似度只用于定位值得核对的样例。""",
        "## 分主题与章长",
        "按参考章直接取平均，便于看每个主题有多少样本。这一节采用按章汇总，和主表九期等权的汇总规则不同。参考排序与自动流程两列均为 nDCG@3，前者用人工章界，后者把未匹配章计零。",
    ]
    length = {
        "up_to_30": "不超过 30 秒",
        "31_to_60": "31 至 60 秒",
        "61_to_120": "61 至 120 秒",
        "over_120": "超过 120 秒",
    }
    for key in ("topic", "duration"):
        rr = [r for r in a["by_group"] if r["group"] == key]
        if key == "duration":
            rr = sorted(rr, key=lambda x: list(length).index(x["name"]))
        p.append(
            table(
                [
                    "主题" if key == "topic" else "时长",
                    "期数",
                    "章数",
                    "参考排序",
                    "自动流程",
                    "有命中",
                    "排序漏选",
                    "候选缺失",
                    "章界未匹配",
                ],
                [
                    [
                        length.get(x["name"], x["name"]),
                        x["episodes"],
                        x["n"],
                        f(x["refrank"]),
                        f(x["score"]),
                        x["hit"],
                        x["miss"],
                        x["outside"],
                        x["unmatched"],
                    ]
                    for x in rr
                ],
            )
        )
    early = [
        x for x in readcsv(ROOT / "tables/analysis/reference_by_chapter.csv") if x["v"] == "3.0"
    ]
    trouble = sorted(early, key=lambda r: float(r["average"]) - float(r["old"]))[:8]
    p.append("## 3.0 的退步案例")
    p.append(
        "3.0 是九期里唯一联合排序低于历史模型的一期。下表按人工章界下联合排序减历史排序的单章 nDCG@3 从小到大列出八项。按失分选例，不能用来估计整体发生率。"
    )
    p.append(
        table(
            ["开始", "参考主题", "人工选图", "历史排序", "联合排序", "变化"],
            [
                [
                    showtime(int(x["start"])),
                    x["topic"],
                    times(x["v"], x["human"]),
                    times(x["v"], x["old_picks"]),
                    times(x["v"], x["average_picks"]),
                    f(float(x["average"]) - float(x["old"])),
                ]
                for x in trouble
            ],
        )
    )
    p.extend(
        [
            "## 排序漏选的原图对照",
            "以下每行都能在匹配章的候选池里找到至少一张人工选图。点击时间可依次看人工选图和模型结果。模型列展示五组基础版的完整前三张。新版速览中的展示顺序可能不同。",
        ]
    )
    for code, caption in reasons.items():
        group = [z for z in ref if z["reason"] == code]
        if code != "miss":
            p.append("## " + caption)
        rows = []
        for r in group:
            v = r["v"]
            n = r["auto_index"]
            x = index.get((v, r["j"]))
            name = r["topic"] + ("（标记冲突）" if r["status"] == "X" else "")
            cell = [
                v,
                showtime(int(r["start"])) + "–" + showtime(int(r["end"])),
                name,
                times(v, r["reference"]),
            ]
            if code != "unmatched":
                cell += [n, r["auto_topic"], times(v, r["proposal"])]
            if code == "miss":
                cell += [
                    x["first_rank"],
                    "两秒内相似"
                    if x["nearby"] == "1"
                    else "画面相似"
                    if x["similar"] == "1"
                    else "—",
                ]
            rows.append(cell)
        header = ["期", "参考时段", "参考主题", "人工原图"]
        if code != "unmatched":
            header += ["自动章", "预测主题", "前三张原图"]
        if code == "miss":
            header += ["原排名", "近似情况"]
        p.append(table(header, rows))
    p += [
        "## 建议复核是否配图",
        """模型共提示 67 章。这里按 IoU 匹配后的人工记录区分，其中 29 章明确无需图，15 章有明确选图，另有未匹配、空记录和标记冲突的章节。由于存在误提示，三个可浏览版本均保留原图。""",
    ]
    names = {
        "A": "无需图",
        "B": "有选图",
        "C": "已完成但空白",
        "D": "未完成",
        "X": "记录冲突",
        "": "无对应章",
    }
    rows = [
        [
            r["v"],
            r["index"],
            showtime(int(r["start"])),
            r["topic"],
            names[r["ref_status"]],
            times(r["v"], r["rank"]),
        ]
        for r in left
        if r["warning"] == "1"
    ]
    p.append(table(["期", "章", "开始", "预测主题", "参考记录", "备选原图"], rows))
    from report_extra3 import order_examples

    p.extend(order_examples())
    doc("error", "选图误差与原图复核", p)


def review():
    first = read(ROOT / "review_first/prompts.json")
    neutral = read(ROOT / "review/prompts.json")
    paired = read(ROOT / "review_pairs/prompts.json")
    p = [
        """**这三份表均未收集新的人工判断。** 旧记录里未选的候选可能适用，所以同秒命中无法充分评价选图。建议评审者先看这页，避免先看模型输出。可以使用服务器中的交互页，或在各自目录复制空表另存。""",
        "## 章首图片对照　每题一章两张图",
        """甲乙图片来自同一个自动章节。请判断哪一张更能概括主题，且画面清楚。可选甲更好、乙更好、相当、都不合适、无法判断。这里包括两种排序首图不同的全部 38 章。两种顺序在甲乙两侧各出现 19 次。结果只反映有分歧的章节。交互页在 review_first/index.html，空表在 review_first/blank.csv。""",
    ]

    def panel_image(item, side):
        im = item["panels"][side][0]["images"][0]
        return "[" + im["clock"] + "](" + im["frame"] + ")"

    p.append(
        table(
            ["题号", "期", "时段", "预测主题", "甲", "乙"],
            [
                [
                    item["id"],
                    item["v"],
                    item["panels"][0][0]["time"],
                    item["panels"][0][0]["topic"],
                    panel_image(item, 0),
                    panel_image(item, 1),
                ]
                for item in first
            ],
        )
    )
    p += [
        "## 甲乙选图对照　每题两章四张图",
        "请看同一期的两个自动章节。两种方案各有四张图，比较哪组能更清楚地交代两个章节，同时减少相似画面。可选甲更好、乙更好、相当、都不合适、无法判断。方案来源已隐藏，分配方式可能从图数推断。每期 2 题，随机抽自两种方案分配不同的位置，只能说明这些位置上的偏好。",
        "评审页为 review_pairs/index.html。空表为 review_pairs/blank.csv。页面内点击的判断仅保存在当前页面，关闭前请把评分 CSV 另存于服务器。",
    ]
    for item in paired:
        p.append(f"""### {item["id"]}　{item["v"]} 期""")
        rows = []
        for a, b in zip(*item["panels"]):
            assert a["time"] == b["time"] and a["topic"] == b["topic"]
            line = lambda r: "　".join(
                "[" + m["clock"] + "](" + m["frame"] + ")" for m in r["images"]
            )
            rows.append([a["time"], a["topic"], line(a), line(b)])
        p.append(table(["时段", "预测主题", "甲", "乙"], rows))
    p += [
        "## 单图评审　每张独立判断",
        """根据参考章的时间和主题，判断每张图是否清楚、完整，能否用于该章速览。可选合适、不合适、不确定。允许同一章全部合适或全部不合适。来源、排名和原有人选记录已隐藏。""",
        """每期 4 章，12 个有选图记录的主题各 3 章，合计 36 章、195 张。抽样按期号和主题平衡，不按模型输赢挑章。这组用于比较早期的人工章界排序方法，不能直接代替上面的自动章节方案评审。评审页为 review/index.html，空表为 review/blank.csv。""",
    ]
    rows = []
    for q in neutral:
        choices = "　".join(
            link(q["v"], m["second"], m["id"] + " " + m["when"]) for m in q["images"]
        )
        rows.append(
            [
                q["chapter"],
                q["v"],
                showtime(q["start"]) + "–" + showtime(q["end"]),
                q["topic"],
                choices,
            ]
        )
    p.append(table(["题号", "期", "时段", "参考主题", "原图"], rows))
    p.append(
        "空白与无法判断均按缺失处理。单图比较只纳入候选已明确评价的整章。三份评审各自统计，不生成总分。"
    )
    doc("review", "章节配图评审材料", p)


if __name__ == "__main__":
    gallery()
    errors()
    review()
