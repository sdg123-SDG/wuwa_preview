"""A chronological stress test, separate from the nine retrospective folds."""

from reportbase3 import *


def main():
    first = t("forward/report.json")
    refit = t("forward/refit.json")
    past = readcsv(ROOT / "tables/forward/per_episode.csv")
    again = readcsv(ROOT / "tables/forward/refit.csv")
    report = t("chronological/report.json")
    time = report["upstream"]
    safety = read(ROOT / "verification/chronological.json")
    info = safety["screen"]
    va = [r["release"] for r in safety["rows"]]
    arr = readcsv(ROOT / "tables/chronological/per_episode.csv")
    labels = dict(
        time="章内位置",
        vision="声画树",
        text="声画与 OCR 树",
        care="329 维压缩树",
        set="集合注意力",
        combined="压缩树与注意力各半",
    )
    s = t("chron_stress/report.json")
    rr = s["stats"]
    primary = one(report["results"], train="refit", schedule="five", model="combined", limit=3)

    def stress(name):
        return one(rr, name="ensemble_" + name)

    blend = stress("both_top")
    orig = stress("orig_top")
    two = stress("both_two")
    brief = stress("both_brief")
    p = [
        f"""**换到后一期视频，先要看模型能否适应自动章界。** 在人工章界上，压缩树与集合注意力的组合达到 0.5021。接到按时间重训的实验二后，五种抽图方式、每章最多三张的 nDCG@3 为 {f(primary["n3"])}。把九期研究中的切点偏移训练与普通树组合迁移到相同五期，结果为 {f(blend["n3"])}。人工章界与自动章界的候选、去重和评价条件不同，两列的差距包含多种影响。""",
        """本页模拟发布顺序。3.4 至 3.8 每次一整期测试，紧邻前一期作验证，训练只使用更早的全部期数。复训版选定训练轮数后，仅把验证期加入第三步的选图训练。每一期内部允许读完整视频。五期均已在九期开发中出现，模型设计可能受到这些数据影响。这里不具备未见外部测试的独立性。""",
        "## 固定人工章节，检验选图的时间迁移",
        """第一个实验只给位置、原始声画、画面文字和字幕等无监督特征，屏蔽上游训练过的类别和主题。分数为人手已有候选上的 nDCG@3。声画与 OCR 使用 901 维，压缩版使用 329 维。集合注意力也使用 329 维。单纯用位置的均值为 0.3908。""",
    ]
    rows = []
    for v in va:
        a = one(past, test=v, method="text")
        get = lambda k: f(one(past, test=v, method=k)["n3"])
        more = lambda k: f(one(again, v=v, method=k)["n3"])
        rows.append(
            [
                v,
                a["valid"],
                a["train"],
                get("vision"),
                get("text"),
                get("combined"),
                more("vision"),
                more("text"),
                more("combined"),
            ]
        )
    p.append(
        table(
            [
                "测试",
                "验证",
                "训练期数",
                "声画",
                "加 OCR",
                "组合",
                "复训声画",
                "复训 OCR",
                "复训组合",
            ],
            rows,
        )
    )
    p.append(
        table(
            [
                "输入与方法",
                "原训练 nDCG",
                "复训 nDCG",
                "复训变化",
                "复训上升期数",
                "复训 P@1",
                "复训 R@3",
            ],
            [
                [
                    labels[k],
                    f(a["n3"]),
                    f(b["n3"]),
                    f"{d['mean']:+.4f}",
                    d["higher"],
                    f(b["p1"]),
                    f(b["r3"]),
                ]
                for b in refit["results"]
                for k in [b["method"]]
                for a, d in [(one(first["results"], method=k), refit["delta"][k])]
            ],
        )
    )
    p += [
        """初测加 OCR 后由 0.4743 提高至 0.4924，五期有四期提高。复训增加一期数据，完整 OCR 树降到 0.4825，组合从 0.4871 提高至 0.5021，五期全升。复训影响因模型而异。""",
        "## 三个实验依次按时间重训",
        """实验一从已缓存的 OpenOCR 结果重新训练线性 SVM。预测训练期的类别时另行排除该期。共训练 26 组不同历史窗口的分类器。只用逐条确认或修改的记录评价，按期等权平均各期有样本类别的 Macro-F1。条件列仅在匹配到 OCR 框的记录上计算。""",
        table(
            ["测试", "用于训练", "验证", "逐块记录", "框匹配", "类别正确", "含漏框 F1", "条件 F1"],
            [
                [
                    r["release"],
                    "、".join(r["train"]),
                    r["valid"],
                    b["n"],
                    b["matched"],
                    b["correct"],
                    f(b["end"]),
                    f(b["conditional"]),
                ]
                for r in safety["rows"]
                for b in [r["screen"]]
            ]
            + [
                [
                    "五期",
                    "—",
                    "—",
                    info["n"],
                    info["matched"],
                    info["correct"],
                    f(info["end"]),
                    f(info["conditional"]),
                ]
            ],
        ),
        """实验二按每折训练期拟合字幕和画面文字的字符 TF-IDF 与 SVD。用三次训练的 174,648 参数 ASRF 预测主题，三路树模型分别估计全部切点、同类切点和换类切点。验证期选择训练轮数、峰值规则与章节主题解码器。此处使用简化版上游，和九期主流程有差别。""",
        table(
            [
                "期",
                "参考章",
                "预测章",
                "主题 Macro-F1",
                "切点 F1@5 秒",
                "切点 F1@10 秒",
                "同类切点@10 秒",
            ],
            [
                [
                    r["v"],
                    r["ref"],
                    r["chapter"],
                    f(r["F"]),
                    f(r["F5"]),
                    f(r["F10"]),
                    ratio(r["H10"], r["nsame"]),
                ]
                for r in time["episodes"]
            ]
            + [
                [
                    "五期",
                    time["refs"],
                    time["chapters"],
                    *[f(time["macro"][k]) for k in ("F", "F5", "F10")],
                    ratio(time["h10"], time["nsame"]),
                ]
            ],
        ),
        f"""实验三只看自动区间和预测数据。先冻结每一章的输出，再配对人工记录。{primary["rank_ref"]} 个有图参考章中，匹配 {primary["rank_match"]} 个，其中 {primary["topic_matched"]} 个主题正确。未匹配章按零分计。单次抽图和五种抽图分别展示至多三张。""",
        table(
            [
                "模型",
                "原训练单次",
                "原训练五种",
                "复训单次",
                "复训五种",
                "复训五种同秒",
                "复训五种近似",
            ],
            [
                [
                    labels[k],
                    *[
                        f(one(report["results"], train=a, schedule=b, model=k, limit=3)["n3"])
                        for a in ("before", "refit")
                        for b in ("one", "five")
                    ],
                    r["recovered"],
                    r["similar"],
                ]
                for k in list(labels)[1:]
                for r in [one(report["results"], train="refit", schedule="five", model=k, limit=3)]
            ],
        ),
        """事先指定的复训组合在五种抽图上，五期均低于可比的完整 OCR 树。差值为 −0.0200。每章能展示的图数上限相同。实际出图数分别为单次抽图 818 和五种抽图 821。限制为两张的对应结果保存在 tables/chronological/mean.csv。""",
        "## 按时间重新训练能容忍切点偏差的模型",
    ]
    r = readcsv(ROOT / "tables/chron_stress/folds.csv")
    get = lambda v, mode: one(r, v=v, name="ensemble_" + mode)
    p += [
        """看过上面的时间结果后，再迁移九期主实验中的树模型做探索。与首轮采用同一批 ASRF 自动章和相同候选时间，只使用验证期之前的数据训练两个分支。原章界分支增加交叉预测的文字信息类别与主题特征，偏移分支在训练期模拟章节起止偏差。主题核只取声画、OCR、版面提示和时间，分折拟合。每组 5 个二分类树模型、4 个偏移训练模型。五组按分数平均。""",
        table(
            [
                "期",
                "匹配有图章",
                "普通树",
                "偏移训练",
                "等权组合",
                "首图命中率",
                "完整同秒",
                "固定两张",
                "按需同秒",
                "按需图文与类别",
            ],
            [
                [
                    v,
                    ratio(m["rank_match"], m["rank_ref"]),
                    *[f(get(v, k)["n3"]) for k in ("orig_top", "shift_top", "both_top")],
                    f(m["p1"]),
                    m["recovered"],
                    get(v, "both_two")["recovered"],
                    get(v, "both_brief")["recovered"],
                    get(v, "both_brief")["typed"],
                ]
                for v in va
                for m in [get(v, "both_top")]
            ],
        ),
        table(
            ["五期汇总", "展示", "nDCG@3", "主题也正确", "同秒", "近似", "图文与类别", "重复图对"],
            [
                [
                    label,
                    u["proposed"],
                    f(u["n3"]),
                    f(u["n3_topic"]),
                    u["recovered"],
                    u["similar"],
                    ratio(u["typed"], u["keys"]),
                    ratio(u["repeats"], u["pairs"]),
                ]
                for name, label in [
                    ("orig_top", "普通树模型"),
                    ("shift_top", "只用偏移训练"),
                    ("both_top", "等权组合"),
                    ("both_two", "组合每章固定两张"),
                    ("both_brief", "组合按需分配"),
                ]
                for u in [stress(name)]
            ],
        ),
        table(
            ["训练组", "普通树", "偏移训练", "等权组合", "固定两张同秒", "按需同秒", "按需 nDCG"],
            [
                [
                    "A" if k == "original" else k,
                    *[
                        f(one(rr, name=k + "_" + m)["n3"])
                        for m in ("orig_top", "shift_top", "both_top")
                    ],
                    one(rr, name=k + "_both_two")["recovered"],
                    one(rr, name=k + "_both_brief")["recovered"],
                    f(one(rr, name=k + "_both_brief")["n3"]),
                ]
                for k in ("original", "B", "C", "D", "E")
            ],
        ),
    ]
    d = s["deltas"]["ensemble_orig_top"]["n3"]
    pchange = s["deltas"]["ensemble_both_two"]["recovered"]
    p += [
        f"""在同一组 274 个章节和 7,668 个候选上，等权组合相对普通树模型的 nDCG@3 变化为 {d["mean"]:+.4f}，{d["higher"]} 期提高，{d["same"]} 期持平，{d["lower"]} 期下降。固定两张与按需方案各展示 548 张，按需多找回 {brief["recovered"] - two["recovered"]} 张，{pchange["higher"]} 期提高。""",
        """这里的按需分配采用基础版规则，结合排序、重复、需求估计和新增词。后文另按时间训练二轮分配模型。图文列的分母只包括这五期有逐条核验的去重记录。只有 5 个不同视频，种子复跑、相近帧和同一章的多张图都不能增加独立样本量。""",
    ]
    from report_extra3 import temporal_extra

    p.extend(temporal_extra())
    doc("chrono", "按发布时间逐期回测　从 3.4 到 3.8", p)


if __name__ == "__main__":
    main()
