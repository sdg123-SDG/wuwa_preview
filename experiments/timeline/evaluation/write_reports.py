"""Build the two report pages from the stored outputs. Never change previously authored project notes."""

from common import *
from review_pages import publish, tab, ft, link, page, MAIN, AUX, INDEX, BLIND, CASES
import csv
from collections import Counter
from episode_score import BUDGET

bt = chr(96)


def load(name):
    return read(ROOT / (name + ".json"))


def csvfile(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def score(x):
    return f"{float(x):.4f}"


def integer(x):
    return f"{int(x):,}"


def pct(x):
    return f"{100 * x:.1f}%"


def diff(x):
    return f"{x:+.4f}"


def span(z):
    return f"[{diff(z['ci'][0])}, {diff(z['ci'][1])}]"


def ratio(x):
    return f"{x['higher']} / {x['same']} / {x['lower']}"


def dec(family="counts", run="three", method="validation"):
    return load(f"order/isolated_{family}/{run}/valid/scores")[method]


def deep(tag, branch="counts"):
    return load(f"deep/isolated_{branch}/{tag}/report")["metrics"]


def verify(family):
    return load("verification/final_isolated_" + family)


def cutrow(label, d):
    return [label, d["n"], score(d["F10"]), score(d["S10"]), d["H10"], score(d["F5"]), d["H5"]]


def modelrow(label, m):
    return [
        label,
        score(m["raw"]["F"]),
        score(m["topic"]["F"]),
        score(m["topic_equal"]["F"]),
        score(m["natural"]["F10"]),
        score(m["equal"]["F10"]),
        m["equal"]["H10"],
    ]


def textrow(label, m):
    return [
        label,
        integer(m["matched"]),
        integer(m["correct"]),
        score(m["conditional"]),
        score(m["end"]),
    ]


def model_table(rows):
    return tab(
        [
            "模型",
            "逐秒主题",
            "自动切分后主题",
            "等量切分后主题",
            "自动 F1@10",
            "等量 F1@10",
            "等量同类命中",
        ],
        rows,
    )


def text_table(rows):
    return tab(["文字方案", "对齐", "类别正确", "仅匹配块 F1", "含漏框 F1"], rows)


def cuts_table(rows):
    return tab(
        ["方法", "预测数", "全部 F1@10", "同类召回@10", "同类命中@10", "全部 F1@5", "同类命中@5"],
        rows,
    )


def block(x):
    return bt + x + bt


s = load("survey")
ref = load("diagnostics/blocks")
words = ref["methods"]
history = load("results/history_paired_roles")
old = history["metrics"]
main = dec()
now = main["metrics"]
off = dec("off")["metrics"]
roles = load("diagnostics/exchange/three")
strict = verify("counts")["strict"]
strict0 = verify("off")["strict"]
out = load("deliver/manifest")
basepage = f"{page(MAIN, '研究结论')}　{page(AUX, '模型与逐期指标')}　{page(INDEX, '机器预测与原帧')}　{page(CASES, '对错案例')}　{page(BLIND, '90 张待复核原帧')}"
where = ROOT.relative_to(PROJECT).as_posix()


def main_report():
    body = [
        "# 《鸣潮》九期前瞻的画面文字归类与章节识别",
        basepage,
        "2026 年 12 月 12 日　3.0 至 3.8 九期留一复验　离线分析　未使用大语言模型",
        "## 结果与建议",
        "建议实验一保留双尺度 OpenOCR、同屏位置配对和轻量分类器。面向人工检索时可再用三个小网络辅助归类。实验二采用轻量分类器输出的 17 类分数，联合 ASRF、时序卷积和双向 GRU 判断主题，独立检测同一主题内部的章节变化。",
        tab(
            ["任务与口径", "前次方案", "本次方案", "变化"],
            [
                [
                    "实验一　含漏框的文字类别 Macro-F1",
                    score(words["old"]["end"]),
                    score(words["ensemble"]["end"]),
                    diff(words["ensemble"]["end"] - words["old"]["end"]),
                ],
                [
                    "实验一　轻量版类别 Macro-F1",
                    score(words["old"]["end"]),
                    score(words["small"]["end"]),
                    diff(words["small"]["end"] - words["old"]["end"]),
                ],
                [
                    "实验二　自动切分后逐秒主题 Macro-F1",
                    score(old["topic"]["F"]),
                    score(now["topic"]["F"]),
                    diff(now["topic"]["F"] - old["topic"]["F"]),
                ],
                [
                    "实验二　自动切分 F1@10 秒",
                    score(old["natural"]["F10"]),
                    score(now["natural"]["F10"]),
                    diff(now["natural"]["F10"] - old["natural"]["F10"]),
                ],
                ["实验二　等量同类命中@10 秒", "162 / 327", "246 / 327", "+84 处"],
                ["实验二　等量同类命中且两侧主题都对", "136 / 327", "232 / 327", "+96 处"],
            ],
        ),
        "与前次方案相比，九期的文字类别、主题、等量切分 F1 和同类召回均逐期改善。以上各项分开判断。含漏框的类别分数衡量已审框能否被定位并分对类，不能用作字符准确率。整套方法同时更换了特征、分类器和解码器，文字类别本身的作用见下文的开关对照。",
        "## 先检查数据与独立性",
        "九期共 34,315 秒，每秒采一帧。497 个已审章节含 488 个内部起点，其中 327 个前后主题相同。13 类主题中待机倒计时有 4,800 秒。自动切分后去掉这些秒，主题 Macro-F1 仍从 "
        + score(old["topic"]["active"])
        + " 提高到 "
        + score(now["topic"]["active"])
        + "。",
        "612 帧有 2,204 个逐块确认或修改的标签，其中 1,388 个确认、816 个修改。无信息占 992 个。3.0 和 3.1 合计占 1,548 个，3.8 只有 28 个。宏平均先在各期实际出现的类别上求 F1 均值，再让九期等权。合计命中数按块或按切点直接相加，两种口径不可互相代替。",
        "每折留一期测试，按版本循环取下一期验证，另七期训练。训练期自身使用另外六期拟合的文字类别和辅助主题预测，验证和测试各用七期模型。对每个上游模型族，共 63 组不同的训练期组合、81 份按期预测。词表、降维、标准化、类别权重、章节转移与时长统计均在允许的训练期估计。可以利用整期视频前后画面，结果适用于录播分析。",
        "新实验不调用大语言模型，不用历史语音或视觉模型的转写、自动推荐标签、人工章名或摘要作模型输入。主方案只依赖原始声画统计、已获准的 OpenOCR Mobile 和从训练期拟合的特征。探索阶段单列试过已有图像端向量，主方案关闭预训练图像与文本向量，且未用语音转写。沿用的 3.x 已审章节在人工校正前有机器初稿。原始历史标签和九期内反复试验都限制了结论，仍需新一期独立检验。",
        "## 实验一　从画面识别文字并分为 17 类",
        text_table(
            [
                textrow(k, words[j])
                for k, j in [
                    ("原 960 + LightGBM", "old"),
                    ("双尺度增强 + 轻量 SVM", "small"),
                    ("上下文 SVM", "context"),
                    ("上下文 SVM + 三种小网络", "ensemble"),
                ]
            ]
        ),
        "从 960 和 1280 两种检测长边合并候选，根据相对位置连接字段和值，再适当扩大文字框、对齐邻帧重复读数、重读短标题下方的孤立单字。分类器使用字符一至三元组、字形格式、坐标及邻居、跨帧重复、字幕和画面中的提示。融合版给上下文 SVM 一半权重，余下一半由多层感知机、集合池化和邻域注意力均分。",
        "后续又把同一词在整期字幕和其他画面中出现的上下文交给 SVM，探索值为 0.6609，分对 1,693 块。相对已选的融合方案只高 0.0016，在 2 期提高、1 期持平、6 期下降。接到匹配的三网章节实验后，等量同类命中从轻量输入的 245 个降至 235 个。保留为单独对照。",
        "同一原始秒以 IoU ≥ 0.5 做一对一框匹配，未对齐参考块按漏判处理。对齐从 1,783 增到 2,010，仍有 194 个参考块未对齐，其中 165 个属于无信息。两种方案都能对齐的 1,754 个块上，分类 Macro-F1 从 0.4696 到 0.6864。在共同对齐块上每期同一文字只留首次，仍从 0.4757 到 0.7090。未标注区域的误检无法据此估算。",
        "剔除无信息的 992 个参考块后，剩下 1,212 个有信息的块，定位且分对类别的数量从 525 增至 877。把框重叠要求收紧到 IoU ≥ 0.70 后，含漏框的类别 Macro-F1 仍从 0.3799 提高至 0.6347。",
        "文字本身另作核验。历史数据只有 4 条明确改字记录。双尺度增强后有 1 条与参考完全一致，加上独立保存的候选改字可到 3 条。这 4 条在开发中已经看过，不能估计中文字符错误率。另有 432 个合成数字和字母例子，双尺度下完整字符串正确 413 个，不能替代真实中文盲测。",
        "## 实验二　从逐秒信息到主题与章界",
        "字幕与屏幕字分开做字符 TF-IDF 和训练期降维，加上音频、画面颜色与边缘、版面、栏目变化、节目进度和归类分数。每折以 ASRF、卷积接双向 GRU、带或不带核岭辅助预测的两组 TCN 为基础，共四个小网络配置，各训练三个种子后等权平均。每网约 20 万至 43 万参数。",
        "章界模型分别学习全部边界、同类内部切点和换类切点。依据前后窗口、重复画面、字幕过渡和标题出现判定是否切开。用验证期全部边界 F1@10 秒选规则，接着仅用验证期主题 Macro-F1 选章节主题解码器。对预测区间逐章判类，允许相邻两章同类。",
        model_table(
            [
                modelrow("前次 ASRF 配对类别", old),
                modelrow("本次单 ASRF，种子 0", deep("clean_asrf_0")),
                modelrow("完整模型，关掉类别", off),
                modelrow("完整模型，加入类别", now),
            ]
        ),
        "自动切分与等量对照分开。旧方案按每段的类别票数决定主题，新方案聚合每秒概率并可用训练期章节顺序。单 ASRF 这一行只聚合本网络的每秒概率。下页另列同一模型、同一投票口径的对照。",
        cuts_table(
            [
                cutrow("原自动", old["natural"]),
                cutrow("新自动", now["natural"]),
                cutrow("原等量", old["equal"]),
                cutrow("新等量，关掉类别", off["equal"]),
                cutrow("新等量，加入类别", now["equal"]),
            ]
        ),
        "等量对照逐期固定旧实验五种方案都能给出的切点数，合计 477 个。每个切点只配一次，间隔至少 12 秒。自动方案不接收人工切点数量，498 个切点生成 507 个预测章节。488 个参考切点中有 408 个落在整十秒，自动方案只有 51 个落在整十秒，未强制取整。",
        "另用每个参考章节一票来核查时长影响，模型依然只使用自己的预测区间。在 497 章中，章节内出现最久的预测主题与人工主题一致的章数从 407 增至 464，平票算未命中。143 个不超过 30 秒的非待机短章从 120 增至 128。这项只反映主题识别，切点位置仍需单独评价。",
        "## 文字类别单独贡献了多少",
        "用相同的三个种子和模型结构重新训练，保留画面文字、字幕及版面，只关掉类别及其变化量。恢复类别后，自动切分的主题 Macro-F1 增加 0.0145，等量同类命中增加 9 处，其中严格要求两侧正确时增加 7 处。三个单种子按 ±10 秒都多找到同类章界。单看逐秒主题，增量只有 0.0020。",
        "结果受切分和解码规则影响。等量切分后的主题 Macro-F1 从 0.8942 变为 0.8891，等量同类命中在 ±5 秒下从 174 变为 173。按期比较，自动切分后的主题只有 4 期提高。现有证据更支持文字类别帮助发现相邻同类章节，尚不能认定它稳定提高主题或精确到 5 秒的定位。",
        "## 只使用一个小时序网络时",
        "计算资源有限时可以选直接训练的约 8.9 万参数时序网络，配合不依赖核岭推断的三头切分器。三个种子自动切分后的主题 Macro-F1 平均 0.8604，等量同类切点命中 245 个。CPU 独立回放和 GPU 结果的最终标签与切点一致。参数量只统计时序网络，仍需 OpenOCR、文字归类和树模型。",
        "## 可以直接查看的结果",
        "- " + page(INDEX, "九期 507 个自动预测章节") + " 可按章查看起点、主题和原帧。",
        "- "
        + page(AUX, "全部逐期数字、类别误差、模型消融与复验记录")
        + " 解释了哪些改动有效，哪些没有采用。",
        "- "
        + page(CASES, "归类对错、改字候选和漏切复核")
        + " 按 17 类查看例子，或按期打开漏切前后的原帧。",
        "- "
        + page(BLIND, "90 张独立抽样帧")
        + " 未显示模型答案，尚未人工标注。建议优先补齐完整文字框、逐字转写和类别，再测真实误检、漏检、字符错误率及原文和类别同时正确的比例。",
        "- 服务器目录 "
        + block(str(ROOT))
        + "。逐块、逐秒和逐章机器结果位于 "
        + block("deliver/")
        + "，误差表位于 "
        + block("diagnostics/")
        + "，复现说明见 "
        + block("README.md")
        + "。原标注和旧报告保持原样。",
    ]
    publish(MAIN, "\n\n".join(body))


def appendix():
    q = [
        "# 模型对照、逐期结果与复现记录",
        basepage,
        "本页按实验顺序保留固定方案、验证期选型和补充探索。每期训练时看不到本期监督标签。多轮探索用过相同九期，差值区间只描述这九期，不代表在新一期中的承诺。",
        "## 一　数据结构及各期划分",
    ]
    rows = []
    for v in VERS:
        tr, val = split(v)
        a = s["by_episode"][v]
        rows.append(
            [
                v,
                val,
                integer(a["seconds"]),
                a["chapters"],
                a["same"],
                a["reviewed_frames"],
                a["reviewed"],
                BUDGET[v],
            ]
        )
    q += [
        tab(
            [
                "测试期",
                "验证期",
                "总秒数",
                "参考章数",
                "同类切点",
                "文字帧",
                "参考块",
                "等量切点数",
            ],
            rows,
        ),
        "各期余下七期训练。九期有 737 张含历史人工审核记录的帧，剔除仅有批量标签的帧后，主评估使用 612 张。除 2,204 个逐块确认或修改的参考块外，另有 1,163 个批量标记块。主方案拟合分类器和字表时均排除批量标记，早期基线与训练来源对照单列。不同来源的标注从未合并成新人工真值。",
        "## 二　实验一逐期表现",
    ]
    bm = words["ensemble"]
    sm = words["small"]
    tm = words["old"]
    q.append(
        tab(
            ["测试期", "参考块", "原对齐", "新对齐", "新分对", "原 F1", "轻量 F1", "融合 F1"],
            [
                [
                    v,
                    bm["folds"][v]["n"],
                    tm["folds"][v]["matched"],
                    bm["folds"][v]["matched"],
                    bm["folds"][v]["correct"],
                    *[score(m["folds"][v]["end"]) for m in (tm, sm, bm)],
                ]
                for v in VERS
            ],
        )
    )
    q += [
        "F1 均为含漏框的文字类别 Macro-F1。文字正确与否需另核验。每期先按人工参考中出现的类做宏平均，缺席的类别不参与该期平均。仅匹配块的分类分数只在对齐成功的子集计算。",
        "## 三　检测、合框与归类模型",
    ]
    variants = [
        ("960 原候选", "s960"),
        ("1280 原候选", "s1280"),
        ("双尺度优先 1280", "native"),
        ("再合并字段与值", "lnative"),
        ("再扩文字框", "lnativerim"),
        ("再跨帧一致化", "lnativerimtrack"),
        ("再重读孤立单字", "isolated"),
    ]
    q += [
        text_table(
            [
                textrow(label, load("kernels/" + k + "/scores")["norm_light+"])
                for label, k in variants
            ]
        ),
        "这组固定分组归一化 SVM 与同屏配对，不加数量规则。先在原始秒做双尺度候选去重，在同一行将字段与紧邻值合为一个块，再按行高的八分之一留出外沿。扩框影响历史框的 IoU，通过率增加不能解释成额外读对了同样多的字。邻帧一致化改变 2,884 次读数。最后一步增加 26 个对齐块，集中于 3.7 的重复版式，243 次孤立单字重读均保留待核验标志。",
        "固定上一步的文字块，分别对比分类器。下表的数量格式规则只区分独立倍数与名称后附数量，不用任何当期实体字典。",
    ]
    gr = load("graph/isolated/scores")
    cr = load("crop/isolated/scores")
    q += [
        text_table(
            [
                textrow("轻量 SVM + 格式规则", sm),
                textrow("上下文 SVM + 格式规则", words["context"]),
                *[
                    textrow(label, gr[k])
                    for label, k in [
                        ("MLP + 格式规则", "mlp_counts"),
                        ("集合池化 + 格式规则", "set_counts"),
                        ("邻域注意力 + 格式规则", "attention_counts"),
                        ("三个网络平均", "mean"),
                        ("三个网络 + 上下文 SVM", "mixed"),
                    ]
                ],
                textrow("限网络组，逐折验证期选型", gr["validation"]),
                textrow("限格式组，逐折验证期选型", load("formats/isolated/scores")["validation"]),
            ]
        ),
        "邻域网络处理自身加最近六个同屏邻居，输入包括相对位置、对齐、框高比和宽比，缺失邻居遮罩。训练期词表不同使单网规模约为 12 万至 19 万参数。验证期选型与看完九期再指定的固定配置分开。0.6593 是固定融合的探索值，没有新留出集。",
        "另从原始图像按 OpenOCR 检测框裁取文字及周围背景，训练新初始化的小型卷积网络。下表是独立复核，未把这条支路写入交付预测。",
        text_table(
            [
                textrow(label, cr[k])
                for label, k in [
                    ("只看裁图", "crop"),
                    ("裁图与字符版面", "both"),
                    ("上项加配对和格式", "both_rules"),
                    ("原融合权重 85%，裁图加规则 15%", "style"),
                    ("逐折验证期选型", "validation"),
                ]
            ]
        ),
        "加裁图分支相对固定融合的平均差 "
        + f"{cr['style']['end'] - bm['end']:+.5f}"
        + "，2 期提高、4 期持平、3 期下降。多分对 3 块不足以支持为全片增加裁图成本。",
        "## 四　17 类的支持数和错误",
    ]
    heading = q.pop()
    more = load("mentions/isolated/scores")
    change = load("mentions/isolated/predictions/manifest")["against_ensemble"]["end"]
    q += [
        "### 补充检验　整期提及上下文",
        "根据整期 OpenOCR 输出查找同一文字在其他时刻出现的位置与栏目。还对字幕中提到该文字时的左右字串和近邻提示建模，字符词表仅在训练期拟合。",
        text_table(
            [
                textrow(label, more[k])
                for label, k in [
                    ("上下文 SVM", "context"),
                    ("加提及次数和版式统计", "mention_rates"),
                    ("加提及处字幕字串", "mentioned_by"),
                    ("加重复位置的栏目提示", "common_layout"),
                    ("加同屏邻居字串", "neighbor_text"),
                    ("全部新增特征", "all"),
                    ("全部特征与三网融合", "combined_all"),
                    ("验证期选型", "validation"),
                ]
            ]
        ),
        "加入全部特征的 SVM 相对上下文 SVM 在 6 期提高、3 期下降。相对主报告融合方案的平均差仅为 "
        + diff(change["mean"])
        + "，配对区间为 "
        + span(change)
        + "，提高、持平、下降期数为 "
        + ratio(change)
        + "。关于两种不同参照，需区分上游单独分类和下游任务的表现。",
    ]
    q.append(heading)
    data = csvfile("diagnostics/block_classes.csv")
    q.append(
        tab(
            ["人工类别", "块数", "含该类期数", "新对齐", "新分对", "原 F1", "融合 F1"],
            [
                [
                    r["label"],
                    r["support"],
                    r["episodes"],
                    r["matched"],
                    r["correct"],
                    score(r["F_before"]),
                    score(r["F_after"]),
                ]
                for r in data
            ],
        )
    )
    q += [
        "单类 F1 汇总九期计数后计算。数量和奖励名称各只有 2 块，且都只出现于一期。数量靠格式规则命中，奖励名称仍全部漏判。这两类没有跨期学习证据。其他重要、活动、卡池和联动周边是优先复核对象。",
        "至少有两个字符且已对齐的 1,903 块中，22 种相同字串对应多种类别，涉及 555 块。例子包括“活动情报”与“全新共鸣者”。栏目提示和实体名称的用途可能真的不同，不能据此直接宣布标签有误。",
        "## 五　重复、训练来源与文字核验",
    ]
    c = ref["cohorts"]
    q.append(
        tab(
            ["参考子集", "块数", "原 F1", "轻量 F1", "融合 F1"],
            [
                [
                    t,
                    c[k]["rows"],
                    *[score(c[k]["methods"][j]["end"]) for j in ("old", "small", "ensemble")],
                ]
                for t, k in [
                    ("人工确认", "accept"),
                    ("人工修改", "edit"),
                    ("两种方案共同对齐", "common"),
                    ("共同对齐且同一期同字只留首次", "unique"),
                    ("共同对齐且训练期未见字串", "novel"),
                    ("共同对齐且训练期出现过字串", "shared"),
                    ("至少两期出现的类别", "recurring_classes"),
                ]
            ],
        )
    )
    q += [
        "去重与未见字串检查限于共同对齐的块，使用本次 OCR 规范化字串判定出现情况。训练期指该折有监督对齐的七期，字串未见包括识别异写。旧方案正确而本次错误的共同对齐块有 58 个，反向改善有 335 个。"
    ]
    sensitivity = load("diagnostics/sensitivity")
    oq = sensitivity["ocr"]
    q += [
        "### 框重叠与类别集合敏感性",
        "直接复用新旧两份已冻结的逐块预测，分别改变框重叠门槛。重新做一对一配对，保留全部 2,204 个分母。门槛 0.50 时逐块判断必须与主评估一致。这里没有重训或更改预测。",
        tab(
            ["IoU 最低值", "原对齐数", "新对齐数", "原 F1", "轻量 F1", "融合 F1", "整期提及 F1"],
            [
                [
                    k,
                    a["old"]["matched"],
                    a["ensemble"]["matched"],
                    *[score(a[t]["end"]) for t in ("old", "small", "ensemble", "mentions")],
                ]
                for k, a in oq.items()
            ],
        ),
        "只把有信息的类别纳入宏平均时，从无信息误判到有信息的预测仍然算作该类误报。另一种严格定义取当期预测与真值的类别并集，不忽略只在预测中出现的类别。以下门槛恢复到 0.50。",
        tab(
            ["方法", "有信息块对齐 / 1212", "有信息块分对 / 1212", "有信息类 F1", "类别并集 F1"],
            [
                [
                    t,
                    d["content_matched"],
                    d["content_correct"],
                    score(d["content_macro"]),
                    score(d["union_macro"]),
                ]
                for t, k in [
                    ("原方案", "old"),
                    ("轻量 SVM", "small"),
                    ("融合归类", "ensemble"),
                    ("整期提及", "mentions"),
                ]
                for d in [oq["0.50"][k]]
            ],
        ),
    ]
    raw = load("reads/isolated/audit")["corrected_cases"]
    cands = load("reads/isoguarded/audit")["corrected_cases"]
    q += [
        tab(
            ["原帧", "历史人工改字", "原始输出", "旁列候选或原文"],
            [
                [
                    link(a["v"], a["t"], a["v"] + " " + ft(a["t"])),
                    a["target"],
                    a["prediction"] or "未对齐",
                    b["prediction"] or "未对齐",
                ]
                for a, b in zip(raw, cands, strict=True)
            ],
        ),
        "候选仅对置信度偏低的字串启用，需要相邻多个时刻有更强读数，并有字幕与标题或引号证据。全片有 50 条建议，不覆盖识别原文，未用于分类或章节训练。",
        "辅助试验用 108 张真实背景，在内存中加入已知的日期、倍数、时间与英文数字串。各组用同样的 432 个合成目标，按整串完全一致计数，不覆盖原帧。",
    ]
    synthetic = load("controlled/summary")["all"]
    q.append(
        tab(
            ["识别输入", "对齐数", "整串正确", "字符错误率"],
            [
                [label, synthetic[k]["matched"], synthetic[k]["exact"], score(synthetic[k]["cer"])]
                for label, k in [
                    ("960", "s960"),
                    ("1280", "s1280"),
                    ("双尺度", "dual"),
                    ("已知裁切位置", "known_crop"),
                ]
            ],
        )
    )
    q += ["## 六　实验二逐期结果"]
    a = history["folds"]
    b = main["folds"]
    q += [
        tab(
            [
                "版本",
                "原主题",
                "新主题",
                "新主题去待机",
                "自动切点数",
                "原等量 F1@10",
                "新等量 F1@10",
                "同类命中变化 / 真值",
            ],
            [
                [
                    v,
                    score(a[v]["topic"]["F"]),
                    score(b[v]["topic"]["F"]),
                    score(b[v]["topic"]["active"]),
                    b[v]["natural"]["n"],
                    score(a[v]["equal"]["F10"]),
                    score(b[v]["equal"]["F10"]),
                    f"{a[v]['equal']['H10']} → {b[v]['equal']['H10']} / {b[v]['equal']['nsame']}",
                ]
                for v in VERS
            ],
        ),
        "主题为自动切分后逐秒分数，切分对照采用相同测试期切点数。对齐使用一对一匹配，先最大化容差内的命中数，再最小化总距离。标准同类命中只要求定位到相邻真值主题相同的边界。严格命中还要求预测边界前后的类别分别与相邻人工主题相同。",
        tab(
            [
                "切分设置",
                "命中所有切点",
                "同类命中",
                "预测两侧同类",
                "两侧均为正确主题",
                "命中点平均偏差",
            ],
            [
                [label, d["tp10"], d["H10"], z["same"], z["both"], f"{z['mae']:.2f} 秒"]
                for label, d, z in [
                    ("旧自动", old["natural"], strict["old_natural"]),
                    ("新自动", now["natural"], strict["new_natural"]),
                    ("旧等量", old["equal"], strict["old_equal"]),
                    ("等量关闭类别", off["equal"], strict0["new_equal"]),
                    ("新等量", now["equal"], strict["new_equal"]),
                ]
            ],
        ),
        "平均偏差仅以匹配成功的全部切点计算。等量数来自前次五种方法各期可选峰数和当期预测数中的最小值。推断时不读取人工章数，未把手工切点的整十秒偏好加入输入。",
        "## 七　固定 ASRF 的递进对照",
    ]
    q.append(
        tab(
            [
                "种子 0 的输入",
                "参数量",
                "逐秒主题",
                "段内投票",
                "段内均值",
                "自动 F1@10",
                "等量同类命中",
            ],
            [
                [
                    label,
                    integer(load(f"deep/isolated_counts/{key}_asrf_0/3.0/out")["parameters"]),
                    score(m["raw"]["F"]),
                    score(m["voted"]["F"]),
                    score(m["topic"]["F"]),
                    score(m["natural"]["F10"]),
                    m["equal"]["H10"],
                ]
                for label, key in [
                    ("原始声画", "avraw"),
                    ("再加相对进度", "timeav"),
                    ("再加字幕", "captions"),
                    ("再加画面字、版面和变化", "cleantext"),
                    ("再加文字类别", "clean"),
                    ("再加核岭辅助主题", "clean_plain"),
                ]
                for m in [deep(key + "_asrf_0")]
            ],
        )
    )
    q += [
        "前五行网络形状和训练流程一致，关闭的输入通道置零。字符一至三元组的 TF-IDF 分别在七个训练期拟合，字幕和画面字各降至 112 维。核岭辅助主题使用时间窗口内的字符、音视频、节目进度与提示词，训练期目标按期交叉拟合。每折训练 320 步，在验证期逐秒主题分最高的检查点保留权重。",
        "固定 ASRF 继续复验三个种子。只增加信息类别时，段内均值主题从三次平均 0.8256 到 0.8298，三个种子的同类命中均值从 213.7 到 217.7。种子 0 显示主题变差，同一组输入增益有波动。",
        tab(
            ["ASRF 种子", "无类别主题", "有类别主题", "无类别命中", "有类别命中"],
            [
                [
                    i,
                    score(j["topic"]["F"]),
                    score(k["topic"]["F"]),
                    j["equal"]["H10"],
                    k["equal"]["H10"],
                ]
                for i in range(3)
                for j, k in [(deep(f"cleantext_asrf_{i}"), deep(f"clean_asrf_{i}"))]
            ],
        ),
        "## 八　时序模型和切分器",
    ]
    q += [
        model_table(
            [
                modelrow(label, deep(k + "_0"))
                for label, k in [
                    ("ASRF", "clean_asrf"),
                    ("辅助主题 + ASRF", "clean_plain_asrf"),
                    ("辅助主题 + 卷积加双向 GRU", "clean_plain_mix"),
                    ("TCN", "clean_tcn"),
                    ("辅助主题 + TCN", "clean_plain_tcn"),
                ]
            ]
            + [
                modelrow("三个种子，未加顺序约束", dec(method="none")["metrics"]),
                modelrow("训练期转移与时长，固定规则", dec(method="duration")["metrics"]),
                modelrow("验证期选择解码器", now),
            ]
        ),
        "表前五行使用种子 0 及各自的切分头。后面三行共用 12 个时序网络和同一套自动章界。完全不按章节聚合时为 0.8840。预测章内直接求概率均值略有下降，加入训练期学到的首尾、转移和时长信息后才出现最终收益。",
        "章界额外使用 LightGBM。以距离最近人工切点的秒数生成高斯软目标，宽度分别为 5 秒与 3 秒。训练期学习全部、同类和换类三种信号，独立于逐秒主题。验证期先选检查点，再按全部章界 F1@10 秒选峰值规则。下表按相同数量比较各切分输出。",
    ]
    q.append(
        cuts_table(
            [
                cutrow(label, load(f"cuts/isolated_counts/{k}/report")["metrics"]["equal"])
                for label, k in [
                    ("单头含变化量", "motion_clean"),
                    ("三头，宽度 5 秒", "motion_special"),
                    ("三头，宽度 3 秒", "motion_focused"),
                ]
            ]
            + [cutrow("主方案", now["equal"])]
        )
    )
    q += [
        "## 九　关闭类别与交叉替换",
        "保持字幕、画面字、版面、核岭分数、其他声画特征与模型结构相同。关闭类别时将时序网络的 80 个类别相关通道及切点模型的 132 个类别相关通道清零，重新训练。自动和等量仍使用各自流程产生的切点。",
        tab(
            [
                "种子",
                "关闭类别主题",
                "加入类别主题",
                "关闭类别同类命中",
                "加入类别同类命中",
                "关闭类别严格命中",
                "加入类别严格命中",
            ],
            [
                [
                    label,
                    score(o["metrics"]["topic"]["F"]),
                    score(n["metrics"]["topic"]["F"]),
                    o["metrics"]["equal"]["H10"],
                    n["metrics"]["equal"]["H10"],
                    o["strict"]["both"],
                    n["strict"]["both"],
                ]
                for label, tag in [
                    ("0", "pure"),
                    ("1", "rep1"),
                    ("2", "rep2"),
                    ("三种子合并", "three"),
                ]
                for h in [load("diagnostics/exchange/" + tag)]
                for o, n in [(h["off_off_validation"], h["on_on_validation"])]
            ],
        ),
        "单种子及合并行的主题列为自动切分，命中列采用等量切分。另把两次训练得到的主题概率和切点列表互换，保持解码规则不变，区分切点本身和类别预测对主题的影响。下列各组均使用相同折、相同秒轴与三种子平均。",
        tab(
            [
                "主题网络含类别",
                "切点模型含类别",
                "逐秒主题",
                "自动段内均值",
                "自动固定转移与时长",
                "自动验证选解码器",
                "等量验证选解码器",
            ],
            [
                [
                    "有" if i == "on" else "无",
                    "有" if j == "on" else "无",
                    score(r["raw"]["F"]),
                    score(roles[k + "none"]["metrics"]["topic"]["F"]),
                    score(roles[k + "duration"]["metrics"]["topic"]["F"]),
                    score(r["topic"]["F"]),
                    score(r["topic_equal"]["F"]),
                ]
                for i in ["off", "on"]
                for j in ["off", "on"]
                for k in [i + "_" + j + "_"]
                for r in [roles[k + "validation"]["metrics"]]
            ],
        ),
        "逐秒主题有小幅改善，自动结果对切点、验证期与解码器选择敏感。尤其是固定转移与时长时，有无类别的高低会反过来。等量同类切点在三次单种子中均有增加，仍须结合逐期区间。",
        "## 十　更复杂的上游与更精细的定位",
        "把上游的归类器从轻量 SVM 换成融合版，完整重做内外折交叉预测。为控制开销，双方匹配为同一种子、带核岭辅助主题的三个时序网络，切分器同步换用相应的类别证据。与 12 网方案不能直接归因比较。",
        model_table(
            [
                modelrow("轻量归类输入", dec("counts", "compare")["metrics"]),
                modelrow("融合归类输入", dec("graph", "compare")["metrics"]),
                modelrow("提及上下文归类输入", dec("mentions", "compare")["metrics"]),
            ]
        ),
        "相对轻量归类，融合方案多分对 14 块，提及方案多分对 23 块，但在相同三网设置中分别少找到 7 个和 10 个同类切点。章节模型继续使用轻量分数。提及方案的 267,617 个预测单独存放在 mentions/isolated/predictions。",
        "补充定位实验在观察主方案后独立开展，未替换交付结果。小型时序卷积网络有 111,320 个参数，训练三个种子，预测距章界多个偏移及近邻信号。局部方案在已有切点前后 6 秒内移动，重排方案可从全片重选位置。两者保持切点数，按验证期 F1@5 秒选策略。另一个时间覆盖动态规划方案按验证期 F1@10 秒选择，使用固定时长解码器。",
        tab(
            ["定位方案", "自动主题", "等量 F1@10", "等量同类@10", "等量 F1@5", "等量同类@5"],
            [
                [
                    name,
                    score(t["topic"]["F"]),
                    score(t["equal"]["F10"]),
                    t["equal"]["H10"],
                    score(t["equal"]["F5"]),
                    t["equal"]["H5"],
                ]
                for name, t in [
                    ("主方案", now),
                    ("定位网局部移动", load("microcut/three/scores")["local"]["metrics"]),
                    ("定位网全片重排", load("microcut/three/scores")["global"]["metrics"]),
                    (
                        "时间覆盖动态规划",
                        load("coverage/isolated_counts/three/valid/valid/report")["metrics"],
                    ),
                ]
            ],
        ),
        "时间覆盖动态规划在等量同类@10 秒上额外命中 4 处，±5 秒少 1 处，自动主题分数也有所下降。局部定位网在等量 F1@5 秒上略有改善，同类命中却减少。各列来自同一方案，不把不同方案的单项最高值拼在一起。",
        "## 十一　13 类主题误差",
    ]
    heading = q.pop()
    chap = sensitivity["chapters"]["total"]
    q += [
        "### 每个参考章节一票",
        "只在评价时使用人工区间。将每个区间内自动预测秒数最多的主题作为该章的一票，平票计错。不能把这个分数理解为同时判对了两端边界。轻量时序网络单列固定种子 0。",
        tab(
            ["参考范围", "章数", "旧判对", "轻量判对", "主方案判对", "旧宏 F1", "主方案宏 F1"],
            [
                [
                    t,
                    chap["main"][k]["n"],
                    *[chap[s][k]["good"] for s in ("old", "light", "main")],
                    score(chap["old"][k]["F"]),
                    score(chap["main"][k]["F"]),
                ]
                for t, k in [
                    ("全部章节", "all"),
                    ("非待机", "active"),
                    ("非待机且不超过 30 秒", "short"),
                    ("非待机且超过 30 秒", "normal"),
                ]
            ],
        ),
        "非待机章节共增加 56 个正确判断，其中 8 个来自短章，48 个来自超过 30 秒的章节。剩余 15 个短章中有 5 个未配到起点，5 个未配到终点，还有 5 个两端均匹配但主题判错。11 个短章全段没有一秒被分到人工主题。对错案例页已逐个列出原帧和偏差。",
    ]
    q.append(heading)
    table = csvfile("diagnostics/isolated_counts/three/valid/topic_classes.csv")
    q += [
        tab(
            ["人工主题", "真值秒数", "预测秒数", "分对秒数", "合并 F1", "最常误判为", "误判秒数"],
            [
                [
                    d["label"],
                    integer(d["seconds"]),
                    integer(d["predicted"]),
                    integer(d["correct"]),
                    score(d["f1"]),
                    d["confused_with"],
                    d["confused_seconds"],
                ]
                for d in table
            ],
        ),
        "按自动切分输出合并九期。开场与主持的 F1 最低。探索玩法与系统有 332 秒误为主线任务与新区域，反过来有 171 秒。对这些类别，建议保留节目主持的过渡语和字幕上下文，单靠标题或画面相似度容易混淆。",
        "## 十二　逐期差值与不确定性",
    ]
    z = main["vs_history"]
    j = roles["on_on_validation"]["relative"]
    q += [
        tab(
            ["比较", "均值差", "提高 / 持平 / 下降", "配对 95% 区间"],
            [
                [label, diff(u["mean"]), ratio(u), span(u)]
                for label, u in [
                    ("融合归类相对原方法", ref["pairs"]["ensemble"]["end"]),
                    ("自动主题相对原方法", z["topic"]["F"]),
                    ("自动切分 F1@10 相对原方法", z["natural"]["F10"]),
                    ("等量同类召回@10 相对原方法", z["equal"]["S10"]),
                    ("等量同类召回@5 相对原方法", z["equal"]["S5"]),
                    ("仅加类别，自动主题", j["topic"]["F"]),
                    ("仅加类别，等量同类召回@10", j["equal"]["S10"]),
                    ("仅加类别，等量 F1@5", j["equal"]["F5"]),
                ]
            ],
        ),
        "以完整期为单位配对重采样 10,000 次，使用第 2.5 和 97.5 百分位。交叉验证各折的训练数据重叠，且使用同批九期进行过方法探索。这些区间用于描述差异和波动，不用于宣称显著性。",
        "## 十四　复验与可追溯性",
    ]
    header = q.pop()
    light = load("verification/slim_cpu")
    summary_light = load("compact/summary")
    assert len(light["details"]) == 54 and light["same_labels"] and light["same_boundaries"]
    assert light["results"]["direct"]["equal"]["H10"] == 245 and set(light["main"].values()) == {
        4345542
    }
    q += [
        "## 十三　单网、轻量时序模型与 CPU 核验",
        "先固定完整方案的章界特征和按验证期选规则的流程，逐一替换主题网络。每行取三个种子各自九期得分的算术平均，所以下表的平均命中数可以带小数。核岭单独使用时无神经网络种子。时序参数量不含共同的 OCR、SVM、树与核岭。",
        tab(
            ["主题模块", "时序参数", "不分章主题", "自动主题", "自动 F1@10", "等量同类命中均值"],
            [
                [
                    label,
                    integer(t["params"]),
                    score(t["raw"]),
                    score(t["topic"]),
                    score(t["natural"]),
                    f"{t['hits']:.1f}",
                ]
                for label, k in [
                    ("仅核岭分类", "ridge"),
                    ("核岭 + ASRF", "asrf_krr"),
                    ("核岭 + 卷积和双向 GRU", "mix_krr"),
                    ("核岭 + TCN", "tcn_krr"),
                    ("TCN，无主题辅助输入", "tcn"),
                ]
                for t in [summary_light[k]]
            ],
        ),
        "保留核岭辅助分支的单 ASRF 接近完整方案的切点表现。若要同时去掉核岭推断，再训练一个 48 通道、6 层深度可分离时序卷积网络。输入只保留训练期有变化的特征，参数量为 89,294 至 89,486。用不含核岭的三头树独立切分，再依据验证期选择主题解码规则。这里不再用预测主题挪动切点，切点数量按验证期确定的阈值自然产生。",
        tab(
            ["轻量方案", "种子 0", "种子 1", "种子 2", "三次均值", "等量同类命中", "严格命中"],
            [
                [
                    label,
                    *[score(x) for x in d["scores"]],
                    score(d["topic"]),
                    d["equal"]["H10"],
                    " / ".join(map(str, d["strict"])),
                ]
                for label, k in [("直接训练", "direct"), ("训练时加核岭软目标", "distill")]
                for d in [light["results"][k]]
            ],
        ),
        "直接训练的小时序网络将自动主题从完整主方案的 0.9065 降到平均 0.8604。自动方案给出 500 个切点，全部 F1@10 秒为 0.7743。等量同类定位命中 245 个，接近主方案的 246 个。要求两边主题也正确时，三次只命中 222、225、224 个，主方案为 232 个。需保留主题精度时继续用主方案。",
        "把两种小时序网络的三个种子、九折共 54 个组合在 CPU 回放，禁止访问核岭预测、测试期标签、旧的切点预算与机器转写。投票前 CPU 和 GPU 分数有微小数值差别。用三头树独立定位时，最终切点和逐秒主题完全一致。若额外用主题微调切点，则软目标分支有少数秒的输出差异。核验范围是已缓存特征到章节，不包含从头计算 OCR 的耗时。",
    ]
    q.append(header)
    replay = {
        k: load("verification/" + k) for k in ("raw", "roles", "trees", "counts", "graph", "pixels")
    }
    assert len(replay["pixels"]) == 1404 and all(x["error"] < 1e-5 for x in replay["pixels"])
    assert all(max(z["errors"].values()) < 3.0e-5 for z in load("verification/retrained/last"))
    assert len(replay["roles"]) == 63 and len(replay["trees"]) == 81
    q += [
        "- 重新从图像读取 612 张已审帧及额外 90 张随机帧，双尺度共 1,404 次。18,197 个原始检测框、文字和置信度均复现，测的是计算一致性。这组额外随机帧与待标注的独立抽样分别生成。",
        "- 禁止访问预训练图像与文本向量、语音转写、机器抄录及推荐标注目录，核对九期原始特征、三套归类器各 63 组训练组合的交叉预测、81 组切分器和 "
        + str(len(replay["counts"]) + len(replay["graph"]))
        + " 个时序网络的主实验及对照检查点。另核对 27 个定位网络和 9 折裁图网络。整期提及对照又复算了 63 组归类器、27 组切点器和 27 个时序网络。验证脚本独立复算 Macro-F1 与切点最大匹配数。",
        "- 在独立目录用相同种子从头重训 ASRF、卷积加双向 GRU 和 TCN 各一折，验证与测试预测及模型权重逐项一致。",
    ]
    path = ROOT / "verification/replication_clean01.json"
    if path.exists() and read(path)["identical"] and read(path)["same_metrics"]:
        q += [
            "- 进一步从两份原始 OpenOCR 缓存、原帧和声画统计开始，在禁止读取预训练向量的全新目录完成九期主方案复训。逐块 JSON 解压后哈希、逐秒数值、预测章节和汇总指标与首次运行完全相同。"
        ]
    q += [
        "- "
        + block(str(ROOT / "README.md"))
        + " 列出了数据来源、运行命令与可核验文件。预先记录的主报告选择见 "
        + block("decision.md")
        + "，后续裁图和定位对照见 "
        + block("extensions.md")
        + "。",
        "补充实验的方案记录见 "
        + block("compact_plan.md")
        + " 和 "
        + block("references_plan.md")
        + "。",
        "旧实验细节见 "
        + page("实验一_轻量识别与归类改进.md", "此前的文字归类对照")
        + " 和 "
        + page("实验二_轻量OCR章节对照.md", "此前的 ASRF 对照")
        + "。本轮只读取旧模型的预测用于比较，无需为新模型生成旧的文本向量。",
        basepage,
    ]
    publish(AUX, "\n\n".join(q))


if __name__ == "__main__":
    assert out["counts"]["n_blocks"] == 267617 and words["ensemble"]["correct"] == 1684
    assert now["equal"]["H10"] == 246 and strict["new_equal"]["both"] == 232
    assert now["natural"]["n"] == 498 and old["equal"]["H10"] == 162
    assert (off["equal"]["H10"], off["equal"]["H5"]) == (237, 174)
    assert (now["equal"]["H5"], now["equal"]["n"]) == (173, 477)
    assert len(load("microcut/check")) == 27 and len(load("crop/isolated/check")) == 9
    assert sum(o["predicted_on_grid"] for o in verify("counts")["verified"].values()) == 51
    appendix()
    main_report()
    print("Built", MAIN, AUX, flush=True)
