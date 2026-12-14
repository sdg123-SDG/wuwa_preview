"""Detailed research supplement. No automatic promotion based on individual test episodes."""

from reportbase3 import *
from statistics import mean


def result():
    p = []
    R = t("analysis/reference.json")
    A = t("analysis/automatic.json")
    a = read(ROOT / "verification/published.json")["results"]
    e = readcsv(ROOT / "verification/audit_display.csv")
    r = readcsv(ROOT / "tables/analysis/reference.csv")
    delta = R["changes"]["average"]["n3"]
    p.extend(
        [
            "## 逐期结果",
            """每一行的测试期均完全留出，下一期循环作为验证，其余七期作训练。第一张表固定人工章界与原候选。历史列来自原项目留期 LambdaRank 的已保存次序。锁定列是首轮四分支，五组平均是五次实验指标取平均，先融合指五组逐帧分数平均后排序一次。""",
        ]
    )
    rows = []
    for v in VERS:
        get = lambda key: float(one(r, v=v, model=key)["n3"])
        info = matchrow(v)
        rows.append(
            [
                v,
                split(v)[1],
                info["positive"],
                f(get("old")),
                f(get("fixed")),
                f(get("pair_mean")),
                f(get("average")),
                f"{get('average') - get('old'):+.4f}",
            ]
        )
    p.append(
        table(["测试", "验证", "有图章", "历史", "锁定", "五组平均", "先融合", "先融合−历史"], rows)
    )
    p.append(
        f"""先融合的九期配对差为 {f(delta["mean"])}。以期为抽样单位重采样 10,000 次，均值差的 2.5% 到 97.5% 分位为 {ci(delta)}。逐次略去一期，剩余均值差为 {f(delta["minus_one_range"][0])}～{f(delta["minus_one_range"][1])}。五组随机种子共享期数，训练折也有重叠。这些范围用于描述波动。"""
    )
    p.append(
        "第二张表直接读自动输出。匹配列是有图参考章中达到 IoU 门槛的个数。固定两张、按需、探索和全三张按整期计算找回的精确秒数。最后两列是自动章界的 nDCG@3，未匹配章计零。"
    )
    rows = []
    for v in VERS:
        rr = {m: one(e, v=v, mode=m) for m in a}
        b = rr["enhanced"]
        rows.append(
            [
                v,
                matchrow(v)["auto"],
                b["matched"],
                b["labels"],
                *[rr[m]["found"] for m in ("two", "brief", "enhanced", "three")],
                f(b["full"]),
                f(rr["three"]["full"]),
            ]
        )
    p += [
        table(
            [
                "期",
                "自动章",
                "匹配",
                "人工张数",
                "固定两张",
                "按需",
                "探索",
                "全三张",
                "探索 nDCG",
                "全三张 nDCG",
            ],
            rows,
        ),
        "## 样本口径与泄漏控制",
        """原始快照 ds_task3_20261121 的 9,560 张候选，1,069 张标为重要，25 张为一般，8,466 张展示价值空白。没有明确的“不需要”单帧标签。“相关”字段为 1,085 条。按展示价值定义人选。少数重要性记录缺少相关性字段，仍按展示价值评价。人工重要与一般不会在同一章混用，二值相关性的 nDCG@3 与分级版本相同。""",
        table(
            ["状态", "章数", "使用方式"],
            [
                ("B　有选图", 419, "排序训练与评价，也作为需图正例"),
                ("A　无需图", 64, "只在是否配图的监督中当无需图"),
                ("C　完成但无选择", 9, "缺失，不当负例"),
                ("D　未完成", 4, "缺失，不当负例"),
                ("X　记录冲突", 1, "3.7 第 4360 秒，保留历史对照，排除于训练和干净评价"),
            ],
        ),
        """历史文件把 X 同时计入了标无需图的项目。现在五组互斥，共 497 章。420 个有选图的章共有 8,025 个候选。103 章人工选图超过三张，人工章界下理论上最多选回 879 张。30 条用途记录和 28 条成组记录全在 3.0。将成组的五章从 3.0 剔除后，该期联合排序仍落后历史约 0.0206。""",
        """训练中的未选候选只表示没有选图记录。排序损失把同章的人选相对提前，二分类树预测被记录的可能性。二者都会受未标图的影响。候选分数经过章内标准化后只能比较本章内次序，显示张数另行建模。""",
        """数据处理基于每秒一帧。保留原始图像、音频统计、OpenOCR 字符串、布局和跨秒变化。已有 OCR 文件仅访问秒数和感知哈希来复现候选规则。实验一预测采用 isolated_counts 分支，实验二连续主题信号来自 isolated/plain 分支按期交叉预测。每个训练视频的监督特征由外层七个训练期里剔除自身的六期拟合。验证及测试都只用七个训练期拟合。硬章节与对外展示的主题取自实验二三种子自动结果。""",
        """首轮只给实验一与实验二已有的按期预测作为相应输入。手写章名、人工摘要、历史语音识别、预训练语言及视觉语言向量、旧排序器分数均未进入特征。旧人工章界只用于参考排序、训练监督和事后评价。主模型只读取未标注的自动候选与上游预测进行独立推理。""",
        "## 实验一与实验二贡献了什么",
        """在每种模型内固定训练方式、折和种子。每行采用相同的章节以及单次抽帧，不扩展候选，不加去重。画面声音组已经包含位置、运动、构图和重复度。OCR 组再加入文字统计、字幕匹配、文字轨迹与章内信息比较。类别和主题分支的预测来自相应训练期。""",
    ]
    x = t("controlled/report.json")
    tags = dict(
        position="位置",
        pixels="画面与声音",
        ocr="再加 OCR 与字幕",
        roles="OCR 再加信息类别",
        topics="OCR 再加主题",
        all="OCR、信息类别和主题",
    )
    p.append(
        table(
            ["模型", "输入", "维数", "人工章 nDCG", "人工章 P@1", "自动章 nDCG", "全片找回"],
            [
                [
                    "二分类树" if z["arch"] == "tree" else "集合注意力",
                    tags[z["layer"]],
                    z["dim"],
                    f(z["n3"]),
                    f(z["p1"]),
                    f(z["auto"]),
                    z["hits"],
                ]
                for z in x["results"]
            ],
        )
    )
    p.append(
        table(
            ["自动章输入变化", "树模型均值差", "树模型区间", "集合注意力均值差", "集合注意力区间"],
            [
                [
                    title,
                    f(x["deltas"]["tree." + key]["auto"]["mean"]),
                    ci(x["deltas"]["tree." + key]["auto"]),
                    f(x["deltas"]["set." + key]["auto"]["mean"]),
                    ci(x["deltas"]["set." + key]["auto"]),
                ]
                for key, title in (
                    ("pixels.ocr", "画面声音 → 加文字"),
                    ("ocr.roles", "文字 → 加类别"),
                    ("roles.all", "文字与类别 → 加主题"),
                    ("ocr.all", "文字 → 同时加类别与主题"),
                )
            ],
        )
    )
    p.append(
        "在更接近原历史实验的补充对照中，外层八期开发，按期内部四折选择相同 LambdaRank 超参数网格，不读取有监督上游标签。下表的文字来自本轮 OpenOCR。"
    )
    p.append(
        table(
            ["特征", "nDCG@3", "P@1", "P@3", "召回@3"],
            [
                [
                    dict(
                        time="时间位置",
                        vision="声画",
                        text="再加 OCR 与字幕",
                        care="压缩成 329 维",
                        baseplus="增加轨迹等完整字段",
                    )[x["model"]],
                    *[f(x[k]) for k in ("n3", "p1", "p3", "r3")],
                ]
                for x in t("nested/report.json")
            ],
        )
    )
    p += [
        "## 排序器与论文方法",
        """首轮的两个提升树分支使用 LightGBM 的 LambdaRank 和二分类目标，各用 1,186 维输入。LambdaRank 按名次交换对指标的影响调整梯度，方法背景见 [Burges 的学习排序综述](https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/)。""",
        """两个深度分支均从头训练。双向 LSTM 含 48,449 个参数，在候选时间序列中建模前后文。集合自注意力网络含 82,049 个参数，在候选之间比较内容。两者输入均为 230 维。参照 [Zhang 等的视频摘要方法](https://arxiv.org/abs/1605.08110) 与 [SetRank](https://arxiv.org/abs/1912.05891) 的建模思路，使用本项目的输入、隐藏层和训练目标。""",
        """一个章为一条候选列表。网络损失用 65% 的归一化人选交叉熵加 35% 的同章人选和未选帧之间的成对 logistic 损失。章内未选帧之间不建立偏好。列表学习的背景见 [Cao 等的 ListNet 论文](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf)。固定四分支对本章候选分别标准化再平均。后续联合排序加入一个输入为 393 维的五种子二分类树分支，与固定四分支分别标准化后各占一半。""",
        """自动章界采用另一套参数。先在原区间、按 5 秒或 10 秒取整、前后各移动 3 秒的五种范围抽取候选。保留仍在自动章节内的秒，以时间去重。对每章候选按视图标准化，取出现视图的平均分，再扣去 0.5 倍的缺席视图比例。第二个分支把训练期内部章界随机移动至多 4、8、12、6、10 秒，偏移不超过相邻章相应长度的 40%，在每个训练视图重算 329 维输入。训练两个种子的二分类树和两个 LambdaRank 模型。""",
        """每个种子组包括 5 个原始树模型与 4 个偏移树模型，两支各占一半。五组取平均后，优先采用首图，后续图片按与已选图的相似程度扣分。三秒内且哈希距离小于 10 的候选在有其他选项时暂时跳过。其余按 0.5 × max(0, 1−最小哈希距离/19) 降分。时间和哈希用于减少重样，不能验证内容完全相同。""",
        """还实现了双向 GRU、TCN、卷积网络、Deep Sets、多视角核回归和局部全局注意力。局部全局分支参照 [PGL-SUM](https://www.iti.gr/~bmezaris/publications/ism2021a_preprint.pdf) 的多范围注意力思路，自动分支网络含 54,961 个参数。表中的适配结果均为项目内实测，未加载论文权重。""",
        "## 多样性与种子稳定性",
    ]
    grid = t("diversity/second/pair/summary.json")["grid"]
    p += [
        """在第一组联合参考排序上，比较不处理、边际相关性重排、硬阈值和基于相似核的行列式重排。验证策略在验证期 nDCG@3 下降不超过 0.005 的候选中选择不同画面数最多的方案。多样性思路参考 [Gong 等的序列行列式模型](https://proceedings.neurips.cc/paper_files/paper/2014/file/5d3b9e06117de70a7e5076cc3ed89e18-Paper.pdf)。本实验用章内贪心重排。""",
        table(
            ["规则", "nDCG@3", "P@1", "不同画面数", "重复图对均值"],
            [
                [name, f(x["n3"]), f(x["p1"]), f(x["distinct"]), pct(x["dup"])]
                for k, name in [
                    ("base_0.0", "原始"),
                    ("mmr_0.5", "MMR 0.5"),
                    ("dpp_0.5", "行列式 0.5"),
                    ("hard_12", "硬间距 12"),
                    ("policy", "验证期选择"),
                ]
                for x in [one(grid, name=k)]
            ],
        ),
    ]
    seeds = t("seed/report.json")
    repeat = t("ref_repeat/report.json")
    rows = []
    for k in ("original", "B", "C", "D", "E"):
        u = one(seeds, tag=k, size="trees")
        v = one(seeds, tag=k, size="full")
        rows.append(
            [
                "A" if k == "original" else k,
                f(one(repeat, tag=k, model="fixed")["n3"]),
                f(one(repeat, tag=k, model="pair")["n3"]),
                f(u["n3"]),
                u["recovered"],
                f(v["n3"]),
                v["recovered"],
            ]
        )
    p += [
        "每组使用不同初始化，在同样九期上完成训练。自动树模型列是扩展候选后的双分支模型。自动加注意力列给原始树 50%、偏移树 25%、局部全局注意力 25%。",
        table(
            ["组", "人工章固定", "人工章联合", "自动树模型", "找回", "自动加注意力", "找回"], rows
        ),
        """第一组自动加注意力在本组高于树模型，但五组平均较低。未按某一组最高分筛选种子，精简版沿用 A，日常五组版按分数等权合并。507 章中，408 章的五套首图一致，246 章的前三张集合完全一致。稳定并不保证选得合适。""",
        "## 视觉自监督对照",
        """用训练期七个视频的画面自建预训练任务。借鉴 [SimCLR](https://proceedings.mlr.press/v119/chen20j.html)，给同一张图做两次轻微缩放、颜色扰动和局部遮挡，比较同批次的两种视图。另试同一秒或哈希距离至多 14 的邻秒构成正对。两个预训练分支固定 15 轮，每轮 85 个 128 样本的批次。编码器 43,424 个参数，推理时去除投影头。每折训练前已剔除验证和测试两期。""",
    ]
    models = t("contrast/summary.json")["scores"]
    p.append(
        table(
            ["冻结编码器", "下游输入", "人工章 nDCG", "自动章 nDCG", "全片找回"],
            [
                [desc, label, f(g["n3"]), f(g["auto"]), g["hits"]]
                for stem, desc in (
                    ("random", "随机"),
                    ("still", "同图预训练"),
                    ("temporal", "邻秒预训练"),
                )
                for tail, label in (
                    ("frozen_linear", "章内线性回归"),
                    ("feature_only", "只用视觉及上下文的树"),
                    ("all_plus", "合入 393 维后的树"),
                    ("set", "合入 393 维后的注意力"),
                )
                for g in [one(models, model=f"contrast/{stem}_{tail}")]
            ],
        )
    )
    p += [
        """预训练改进了纯视觉特征的线性及树模型对照。重点比较中，合入邻秒预训练的树在人工章界和自动章界下分别为 0.5384、0.3287，未超过原 393 维树的 0.5467、0.3343。""",
        "## 二轮排序与有限展示位置",
        """先估计一个候选能否在历史抽图规则下出现。基于近邻章界枚举的混合先验，在识别历史候选资格时平均 AUC 约为 0.869。加入该先验的固定修正使五组平均同秒命中从 397.6 到 401.0，近似命中却从 419.8 到 413.0。此结果说明拟合标注界面的抽样习惯有局限。""",
        """为判断排序漏选能否补救，在每折七个训练期中轮流抽出一期，用其余六期的二分类树与 LambdaRank 给该期打分。由于不同外层折可共享完全相同的训练集，一套随机种子需要 63 个不同的训练期组合。每个组合含四个提升树模型。元模型用分数间隔、排名、画面变化、近邻相似度、候选稳定性和 OCR 等 131 维输入，分别训练逻辑回归、极端随机树与 LightGBM。用前三者估计的均值作为分配依据。""",
        """得分靠前的六个位置单独训练，超出部分使用全列表模型。第一轮始终以新视频为留出单位。训练代理的六期和七期版本都只看未经人工监督的输入。二轮重排可以调整首图，但会损失相近画面的覆盖。速览保留了原五组排序器的顺序，只改变每章展示的前缀长度。""",
    ]
    rer = t("rerank/summary.json")["results"]
    p.append(
        table(
            ["二轮安排", "nDCG@3", "P@1", "同秒", "相近", "图文与类别"],
            [
                [label, f(u["n3"]), f(u["p1"]), u["recovered"], u["similar"], u["typed"]]
                for name, label in [
                    ("base", "五组原排序"),
                    ("keep", "保护首图"),
                    ("free", "允许变更首图"),
                    ("trust", "加大重排权重"),
                ]
                for u in [one(rer, method=name)]
            ],
        )
    )
    p += [
        """基础版为每章保留第一张，以额外张数的估计、需图分数、排名、与前图的差异、新增文字置信度分配剩余位置。分配思路参考 [Gygli 等的受限视频摘要研究](https://openaccess.thecvf.com/content_cvpr_2015/papers/Gygli_Video_Summarization_by_2015_CVPR_paper.pdf)。这里的优化单元是一个章的前三张前缀。""",
        """探索版对每个章的 1、2、3 张设三个互斥的二元变量。每期固定各档章数。对所有方案限制哈希距离小于 7 和小于 12 的图对数、各章重复比例之和、需复核章的额外张数均不得增加。有文字约束时，新增词与类的对数目、聚合置信度、有新增文字的章数均不得下降。这些约束用机器输出计算。""",
        """预设主要方案最大化新增位置的预测命中机会之和。探索性文字加权方案把每个章的增量乘以 1+g/(1+g)，g 是本章新增有效词去重后的置信度总和。整数规划以 HiGHS 求解。分配时的目标函数只用于选图，评价指标从不合成总分。""",
    ]
    optim = t("allocation/report.json")["summary"]
    rows = []
    for method, name in (
        ("base", "基础分配"),
        ("count", "只限制张数"),
        ("duplicate", "再限制重复及提示章"),
        ("quality", "预设文字约束方案"),
        ("quality_gate", "增加需图权重"),
        ("quality_text", "增加新增词权重"),
        ("relaxed", "放开各档章数"),
    ):
        u = one(optim, tag="consensus", method=method)
        rows.append(
            [
                name,
                f(u["n3"]),
                int(u["recovered"]),
                int(u["similar"]),
                int(u["typed"]),
                ratio(u["repeats"], u["pairs"]),
                pct(u["duplicate"]),
            ]
        )
    p.append(
        table(
            [
                "1,014 张的分配规则",
                "nDCG@3",
                "同秒",
                "近似",
                "图文与类别",
                "重复图对",
                "多图章重复率",
            ],
            rows,
        )
    )
    p.append(
        "多图章重复率先在有两张或三张的章中统计重复图对比例，再在每期内和九期间等权汇总。总图对数会随各档章数而变。"
    )
    stress = t("allocation_stress/report.json")
    p.append(
        table(
            ["种子组合", "方案", "平均同秒", "范围", "nDCG@3", "图文与类别", "重复图对数"],
            [
                [
                    "联合排序 × 5" if u["mode"] == "consensus" else "5 × 5",
                    {"base": "基础", "quality": "预设约束", "quality_text": "新增词加权"}[
                        u["method"]
                    ],
                    f"{u['recovered']:.2f}",
                    f"{u['min_hits']}～{u['max_hits']}",
                    f(u["n3"]),
                    f"{u['typed']:.2f}",
                    f"{u['repeats']:.2f}",
                ]
                for u in stress["stats"]
            ],
        )
    )
    p += [
        """第一组新增词加权相对基础分配多找回 15 张，6 期提高，1 期持平，2 期下降。图文与类别多 1 条，按期配对区间包含零。保留探索标记。不同预算的整数分配独立求解，增加总预算不保证每一章之前展示的图片仍全部入选。""",
        table(
            ["每章平均预算", "全片展示", "同秒", "近似", "图文与类别", "nDCG@3"],
            [
                [
                    f"{x['average']:.2f}",
                    x["proposed"],
                    x["recovered"],
                    x["similar"],
                    x["typed"],
                    f(x["n3"]),
                ]
                for x in t("quality_curve/report.json")
                if x["method"] == "quality_text"
            ],
        ),
    ]
    p += [
        "## 章界和配图的联动检查",
        "以下改变的是传给选图器的切点，保持 507 个章和主题顺序相同。只对齐同类时，判断依据是前后预测主题相同。每种都从头抽取候选再排序。下表报告每章最多三张，少量章节可用图片不足三张。",
    ]
    bands = t("interface/summary.json")["stats"]
    idx = dict(native="原切点", five="5 秒对齐", ten="10 秒对齐", same_five="仅同类 5 秒")
    p.append(
        table(
            [
                "切点",
                "主题 Macro-F1",
                "F1@5秒",
                "F1@10秒",
                "同类@10秒",
                "配对有图章",
                "选图 nDCG",
                "同秒",
                "图文与类别",
            ],
            [
                [
                    idx[x["mode"]],
                    f(x["topic"]),
                    f(x["F5"]),
                    f(x["F10"]),
                    ratio(x["H10"], x["nsame"]),
                    x["rank_match"],
                    f(x["n3"]),
                    x["recovered"],
                    x["typed"],
                ]
                for x in bands
                if x["display"] == "top"
            ],
        )
    )
    tol = t("interface/sensitivity.json")["tolerance"]
    p.append(
        table(
            ["容差（秒）", *list(idx.values())],
            [
                [j, *[f(one(tol, mode=m, tol=j)["f1"]) for m in idx]]
                for j in (0, 1, 3, 4, 5, 6, 9, 10, 11, 15)
            ],
        )
    )
    p += [
        """447 个参考章起点落在 5 秒刻度上。固定原预测在 15 秒内配对的 414 个切点，平均绝对偏差仅从 4.326 秒降至 4.215 秒。恰好在整刻度申报容差会放大得分变化。没有替换实验二输出。""",
        "按原始章界改变评价门槛，仅检验评分对配对标准的敏感性。下表中主题错误计零列要求区间和主题同时符合。",
    ]
    p.append(
        table(
            ["最低 IoU", "有图章匹配数", "其中主题正确", "自动章 nDCG", "主题错误计零"],
            [
                [u["threshold"], u["matched"], u["correct"], f(u["n3"]), f(u["n3_topic"])]
                for u in A["sensitivity"]
                if u["display"] == "three"
            ],
        )
    )
    p += [
        "## 是否需要配图",
        """这里使用互斥的 419 个有图章和 64 个明确无需图章。每轮只用验证期选阈值，优先让有图章保留率达到 95%。测试期的保留率不保证达到该阈值。表中的两个识别率是九期宏平均，分子分母列则直接统计总数。""",
        table(
            ["方法", "有图保留", "无需图识别", "有图保留率", "无需图识别率", "平衡准确率", "AUC"],
            [
                [
                    dict(
                        schedule="节奏",
                        topic="预测主题",
                        short="主题与节奏",
                        short_tree="简化树",
                        full="完整输入线性分类",
                        full_tree="完整输入树",
                        mix="使用的组合",
                        always="全部保留",
                    )[u["model"]],
                    ratio(u["tp"], 419),
                    ratio(u["tn"], 64),
                    f(u["recall"]),
                    f(u["reject"]),
                    f(u["balanced"]),
                    f(u["auc"]),
                ]
                for u in t("need/report.json")["gate"]
                if u["rule"] == "safe"
            ],
        ),
    ]
    from report_extra3 import chapter_order

    p.extend(chapter_order())
    data = t("analysis/models.json")
    p += [
        "## 81 个固定候选对照",
        """表名对应 scores 下的配置与逐期预测。每行都使用人工章界与单次抽图的自动章界分别评价。此处尚未应用五视图、时间去重与图片数量分配。参数量只标明单个神经网络的可训练参数，树、核模型及混合配置省略。对照存在共享训练分支。""",
        table(
            [
                "实验目录与配置",
                "网络参数",
                "人工章 nDCG",
                "P@1",
                "P@3",
                "召回@3",
                "自动章 nDCG",
                "全片同秒",
            ],
            [
                [
                    x["model"],
                    x["parameters"] or "—",
                    *[f(x[k]) for k in ("n3", "p1", "p3", "r3", "automatic")],
                    x["recovered"],
                ]
                for x in data
            ],
        ),
    ]
    doc("methods", "模型对照、逐期指标与稳定性", p)


if __name__ == "__main__":
    result()
