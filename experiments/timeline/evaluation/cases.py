"""Read-only error cases from all nine test folds. Do not alter the annotation database."""

from common import *
from review_pages import publish, tab, ft, link, page, MAIN, AUX, INDEX, BLIND, CASES
from lexicon import norm
from collections import Counter, defaultdict
import csv


def content(path):
    with path.open(encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def frame(r):
    return link(r["episode"], int(r["second"]), r["episode"] + " " + ft(int(r["second"])))


def clean(s):
    return (
        str(s)
        .translate(str.maketrans("[]()*|" + chr(96), "［］（）＊／｀"))
        .replace("\r", " ")
        .replace("\n", " ")[:60]
    )


def generate():
    docs = [
        f"# 文字归类、候选改字与漏切复核",
        f"{page(MAIN, '实验结论')}　{page(AUX, '逐期指标')}　{page(INDEX, '章节索引')}　{page(BLIND, '独立复核抽样')}",
        "这里显示机器答案及已有人工类别，用于复核判断，不能当作独立盲测。点击时间可查看原始帧。文字列是新方案 OCR 读数，未对齐表示历史参考框没有得到合格的新框。旧模型有时读到不同字串。",
        "## 一　分类改进与退步",
        "按人工类别分组，分别统计从未分对到分对、从分对到未分对、两次都未分对和两次都正确的块数。包含未对齐块。每类每种结果最多展示第一个例子，并优先显示退步和仍错情况。完整的 2,204 条对照在服务器的 diagnostics/block_errors.csv。",
    ]
    src = content(ROOT / "diagnostics/block_errors.csv")
    assert len(src) == 2204
    groups = defaultdict(list)
    tot = Counter()
    summary = []
    cases = []
    for r in sorted(src, key=lambda x: (x["episode"], int(x["second"]), x["id"])):
        got = r["target"] == r["ensemble"]
        was = r["target"] == r["old"]
        m = ("均对" if was else "改善") if got else ("退步" if was else "仍错")
        groups[r["target"], m].append(r)
        tot[m] += 1
    for c in CLASSES:
        cols = ("改善", "退步", "仍错", "均对")
        summary.append([c] + [len(groups[c, m]) for m in cols])
        for k in ("退步", "仍错", "改善", "均对"):
            for r in groups[c, k][:1]:
                cases.append(
                    [
                        c,
                        k,
                        frame(r),
                        clean(r["word"]) or "未对齐",
                        r["old"],
                        r["small"],
                        r["ensemble"],
                    ]
                )
    assert tot["改善"] - tot["退步"] == 490
    summary.append(["总计"] + [tot[m] for m in cols])
    docs += [
        tab(["人工类别", *cols], summary),
        tab(["人工类别", "对比", "原帧", "新 OCR", "旧预测", "轻量预测", "融合预测"], cases),
        "## 二　同一读数对应过多种标签",
        "字串规范化后统计。每种标签各列最早一处原帧和出现次数。相同文字在不同栏目里可以有不同用途，复核时需要结合版面判断。",
    ]
    amb = read(ROOT / "diagnostics/blocks.json")["ambiguity"]["counts"]
    ambrows = []
    for word, cs in amb.items():
        info = []
        for c, n in cs.items():
            rs = [r for r in src if r["target"] == c and norm(r["word"]) == word]
            assert len(rs) == n
            info.append(f"{c} {n} 次 " + frame(rs[0]))
        ambrows.append([clean(word), sum(cs.values()), "　".join(info)])
    docs += [
        tab(["规范化读数", "次数", "历史人工标签和原帧"], ambrows),
        "## 三　待核验的 50 条改字建议",
        "每条都保留原字。支持数为邻近时段中出现对应候选的不同秒数。分类训练和预测均未使用建议。",
    ]
    patches = []
    for v in VERS:
        for q in read(ROOT / f"reads/isoguarded/{v}.changes.json"):
            patches.append(
                [
                    link(v, q["t"], v + " " + ft(q["t"])),
                    clean(q["from_ocr"]),
                    clean(q["to_ocr"]),
                    round(q["confidence"], 3),
                    q["support"],
                ]
            )
    assert len(patches) == 50
    docs += [
        tab(["原帧", "识别原文", "旁列候选", "原置信度", "支持秒数"], patches),
        "## 四　同类切点的漏切清单",
        "以下是自动切分或等量对照在 ±10 秒一对一匹配下未匹配的全部同类参考切点。自动方案漏 79 处，等量对照漏 81 处。点击参考时间、前后各五秒查看画面。带正负号的数字是配对成功时相对人工切点的秒数偏差，正值表示偏晚。无匹配不一定代表附近完全没有切点，密集切点也可能竞争同一位置。",
    ]
    bounds = content(ROOT / "diagnostics/isolated_counts/three/valid/boundaries.csv")
    same = [r for r in bounds if r["same"] == "1"]
    assert (
        len(same) == 327
        and sum(not r["natural"] for r in same) == 79
        and sum(not r["equal"] for r in same) == 81
    )
    union = 0
    for v in VERS:
        mx = read(PREP / ("v" + v + ".json"))["seconds"] - 1
        entries = []
        for r in same:
            if r["episode"] != v or (r["natural"] and r["equal"]):
                continue
            t = int(r["second"])

            def offset(k):
                return f"{int(r[k]) - t:+} 秒" if r[k] else "无匹配"

            entries.append(
                [
                    link(v, t),
                    r["before"],
                    link(v, max(0, t - 5)),
                    link(v, min(mx, t + 5)),
                    offset("old"),
                    offset("equal"),
                    offset("natural"),
                ]
            )
        union += len(entries)
        docs += [
            f"## 版本 {v}",
            tab(["人工切点", "前后主题", "前帧", "后帧", "旧等量", "新等量", "新自动"], entries)
            if entries
            else "两种规则均已命中全部同类切点。",
        ]
    short = read(ROOT / "diagnostics/short_chapters.json")
    docs += [
        "## 五　15 个主题未判对的短章",
        "取不超过 30 秒的非待机章节，在人工区间内统计自动预测主题各自占用的秒数，以最长者判定，平票算错。章界采用自动结果的 ±10 秒一对一匹配。参考时间指向原帧。起止偏差用秒表示，缺表示无匹配。",
        "在 143 个短章中，84 个两端都匹配，其中 5 个主题未判对。其余 59 个至少一端未命中，其中 10 个主题未判对。同一个漏切可能影响相邻两章。不能将所有误差都归因于漏切。",
    ]
    case_rows = []
    for r in short["errors"]:
        v = r["episode"]
        a = r["start"]
        b = r["end_exclusive"]
        fmt = lambda x: "缺" if x == "" else f"{x:+}"
        case_rows.append(
            [
                v,
                link(v, a),
                link(v, (a + b) // 2),
                r["seconds"],
                r["target"],
                r["majority"] + ("（平票）" if r["tie"] else ""),
                r["good_seconds"],
                fmt(r["left_offset"]),
                fmt(r["right_offset"]),
            ]
        )
    docs += [
        tab(
            [
                "版本",
                "起点",
                "中点",
                "时长",
                "人工主题",
                "预测最长主题",
                "分对秒数",
                "起点偏差",
                "终点偏差",
            ],
            case_rows,
        )
    ]
    publish(CASES, "\n\n".join(docs))
    print(tot, len(cases), len(ambrows), len(patches), union)


if __name__ == "__main__":
    generate()
