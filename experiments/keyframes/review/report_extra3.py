"""Additional ablations and error tables. All tests separate the nine historical folds and the five overlapping temporal windows."""

from reportbase3 import *


def chapter_order():
    a = read(ROOT / "verification/order_audit.json")
    ss = t("shortlist/results.json")
    spec = t("shift_context/summary.json")
    names = {
        "raw": "保留原排位",
        "probability": "按二轮概率排序",
        "order": "两次预测结合后只调顺序",
        "one_swap": "保留首图，至多替换一张",
        "swap_order": "先替换再调序",
    }
    axes = {"loeo": "九期留一", "chrono": "五期时间回测"}
    p = [
        "## 把类别和主题加入偏移分支的对照",
        """在时间回测中发现 3.8 有 14 章候选可用却未命中，因而追加这个测试。对所有折采用同一方案。第一分支始终使用 393 维。第二分支在已有的 329 维有偏移数据上，追加文字类别 17 维、类别统计 15 维、章内上下文 13 维与主题信息 19 维。预测某一期的类别和主题时，先从训练数据中排除该期。验证期、切点、候选、训练种子和去重方式均保持一致，维数改变也会影响树模型的随机特征抽样。""",
    ]
    types = {
        "old": "原双分支",
        "new": "第二分支加类别与主题",
        "half": "第二分支新旧各半",
        "plain": "单独原偏移",
        "rich": "单独新偏移",
    }
    p.append(
        table(
            ["范围", "分支", "nDCG@3", "同秒", "近似", "图文与类别", "重复图对"],
            [
                [
                    axes[r["scope"]],
                    types[r["method"]],
                    f(r["n3"]),
                    r["recovered"],
                    r["similar"],
                    ratio(r["typed"], r["total"]),
                    ratio(r["repeats"], r["pairs"]),
                ]
                for r in spec["results"]
                if r["tag"] == "ensemble"
            ],
        )
    )
    p += [
        """双分支中的替换版在九期同秒多一张，近似少两张。五期时间回测的排序分下降，3.8 本期从 0.1903 到 0.1884。保留原偏移分支。""",
        "## 展示顺序与换图",
        """对已经选中的图，试验只改变首图和后续顺序。各折使用训练集内部的留出预测训练二轮分类器，给每张候选估计人工同秒命中的机会，推理时取五套二轮预测均值。这里的概率只用来排序。主方案沿用前面重排实验的系数，按章内标准化的第一轮分数乘 0.65，加上二轮概率对数几率标准化后的分数乘 0.35。概率截到 0.01 至 0.99，最后只在原展示集合内降序排列。""",
        """换图对照固定第一张，最多换掉另一张。只考虑去重前前六名，要求初排分数下降不超过章内标准差的 0.5 倍，且替换后预测命中机会增加。保留原先长度至少二且置信度不小于 0.35 的有效文字和类别对，不增加重复图、极近图和三秒内近似图的对数。约束应用于机器预测，各章中的真实信息覆盖另行评价。""",
        """下表把速览和全三张分别排序。五期回测的一章只有两张。速览在九期使用 1,014 张，在五期回测使用 548 张，均采用 A 组模型估计命中机会并按新增文字加权分配。每种方案都保持章数和各章张数。首图比例按有图参考章计算，未匹配计零。""",
    ]
    for scope in axes:
        rows = []
        for view, title in (("brief", "速览"), ("full", "完整")):
            for k, label in names.items():
                r = one(ss["results"], tag="mean", scope=scope, budget_name=view, arm=k)
                rows.append(
                    [
                        title,
                        label,
                        f(r["n3"]),
                        f(r["p1"]),
                        r["recovered"],
                        r["similar"],
                        r["typed"],
                        r["repeats"],
                        r["first"],
                        r["swaps"],
                    ]
                )
        p += [
            f"### {axes[scope]}",
            table(
                [
                    "集合",
                    "规则",
                    "nDCG@3",
                    "首图比例",
                    "同秒",
                    "近似",
                    "图文与类别",
                    "重复图对",
                    "首图变化",
                    "换图章",
                ],
                rows,
            ),
        ]
    p.append(
        table(
            ["范围", "集合", "nDCG 增量", "按期重采样区间", "上升", "持平", "下降", "首图比例增量"],
            [
                [
                    axes[k],
                    title,
                    f(u["mean"]),
                    ci(u),
                    u["higher"],
                    u["same"],
                    u["lower"],
                    f(ss["changes"][k + "." + b + ".order"]["p1"]["mean"]),
                ]
                for k in axes
                for b, title in [("brief", "速览"), ("full", "完整")]
                for u in [ss["changes"][k + "." + b + ".order"]["n3"]]
            ],
        )
    )
    q = a["summary"]
    p += [
        f"""只调顺序，九期和时间回测都提高，区间均跨零，作为探索版保留。五套二轮模型单独处理九期速览，nDCG@3 为 0.3472 至 0.3498，均高于原序 0.3440。只复用分配阶段已有的 A 组概率为 {f(q["light"]["n3"])}，首图比例 {f(q["light"]["p1"])}，不增加权重。""",
        f"""交互版 ordered 先排速览图片，展开时把备选追加在后，保证首图不变。按这个实际展开顺序核算，完整 1,521 张为 {f(q["expanded"]["n3"])}。表中独立对三张重排为 {f(q["full"]["n3"])}，保存在 full_order.json。三种顺序的全三张图片集合一致。""",
    ]
    rr = readcsv(ROOT / "verification/order_metrics.csv")
    prior = readcsv(ROOT / "verification/audit_display.csv")
    rows = []
    for v in VERS:
        prev = one(prior, v=v, mode="enhanced")
        curr = one(rr, v=v, mode="brief")
        small = one(rr, v=v, mode="light")
        rows.append(
            [
                v,
                f(prev["full"]),
                f(small["n3"]),
                f(curr["n3"]),
                f(float(curr["n3"]) - float(prev["full"])),
                f(prev["p1"]),
                f(curr["p1"]),
                curr["found"],
            ]
        )
    p += [
        "### 九期速览最终显示顺序",
        table(
            [
                "期",
                "分配后原序",
                "复用已有概率",
                "五组概率调序",
                "调序变化",
                "原首图比例",
                "新首图比例",
                "同秒找回",
            ],
            rows,
        ),
    ]
    return p


def order_examples():
    rows = readcsv(ROOT / "verification/order_changes.csv")

    def status(r):
        if r["evaluated"] == "0":
            return "无配对的有图记录"
        if r["before_hit"] < r["after_hit"]:
            return "新增首图命中"
        if r["before_hit"] > r["after_hit"]:
            return "失去首图命中"
        return "两张均命中" if r["before_hit"] == "1" else "两张均未命中"

    return [
        "## 38 章首图变更的原图对照",
        """首图改动不改变每章速览的图片集合。有 33 章匹配到有图参考章，11 章由未命中变为命中，4 章相反。没有匹配的有图记录时，无法对这次更换作人工偏好判断。点击前后时间可看原图。""",
        table(
            ["期", "章", "预测主题", "原首图", "新首图", "记录变化"],
            [
                [
                    r["v"],
                    r["chapter"],
                    r["topic"],
                    link(r["v"], r["before"]),
                    link(r["v"], r["after"]),
                    status(r),
                ]
                for r in rows
            ],
        ),
    ]


def temporal_extra():
    data = t("chron_stress/allocation.json")
    est = data["estimates"]["quality_text"]
    labels = {"base": "基础按需", "quality": "二轮约束", "quality_text": "二轮约束加文字权重"}
    cells = [
        one(data["results"], rank="ensemble", fit=k, method=m)
        for m, k in (("base", "prior"), ("quality", "original"), ("quality_text", "original"))
    ]
    p = [
        "## 五期时间回测中的二轮分配",
        """确认偏移训练效果后，又按时间拟合二轮分配。每折 3 到 7 个训练期内，每次留出一期完整视频，利用另外 2 到 6 期训练第一轮代理模型。在排除的视频上预测，获得训练二轮分类器的输入。给测试期评分时代理模型只使用该折训练期。3.6 第 3060 秒起的 12 秒章节只产生两张候选，固定该章的基础分配，其余章进行同样的整数规划。""",
        table(
            ["548 张的分配", "nDCG@3", "同秒", "近似", "图文与类别", "重复图对", "张数改变的章"],
            [
                [
                    labels[u["method"]],
                    f(u["n3"]),
                    u["recovered"],
                    u["similar"],
                    ratio(u["typed"], u["total"]),
                    ratio(u["repeats"], u["pairs"]),
                    u["moves"],
                ]
                for u in cells
            ],
        ),
        table(
            [
                "排序与分配种子",
                "方案",
                "次数",
                "同秒均值",
                "范围",
                "近似均值",
                "图文与类别均值",
                "nDCG@3",
            ],
            [
                [
                    "联合排序" if r["tag"] == "ensemble" else "交叉组合",
                    labels[r["method"]],
                    r["n"],
                    f"{r['recovered']:.2f}",
                    f"{r['lo']}～{r['hi']}",
                    f"{r['similar']:.2f}",
                    f"{r['typed']:.2f}",
                    f(r["n3"]),
                ]
                for r in data["overview"]
            ],
        ),
        """第一组的文字加权分配从 152 到 154 张，2 期提高、2 期不变、1 期下降，按期重采样的增量区间含零。交叉组合下平均同秒命中较多，图文与类别从 52.20 降至 51.56。为以后新视频保留基础按需分配作为优先方案。九期成品另保留二轮和首图探索版便于对照。""",
        """在刚才的 154 张命中方案上，只对同章已选中的图重新排序。首图命中比例由 0.2588 提高到 0.2716，nDCG@3 从 0.2487 到 0.2511。保持每章原有的展示图片，改变的只有顺序。""",
        "## 漏选的来源",
    ]
    agg = readcsv(ROOT / "tables/chron_stress/causes_totals.csv")
    p += [
        """按每个自动章最多三张的基础联合排序检查。最后三列均是排序漏选章的子集，可能重叠。近似定义为感知哈希距离不超过 6。""",
        table(
            [
                "测试",
                "有图章",
                "有命中",
                "未匹配",
                "缺候选",
                "排序漏选",
                "人选在第 4 到 6",
                "视觉近似",
                "两秒内也近似",
            ],
            [
                [
                    u[k]
                    for k in (
                        "v",
                        "n",
                        "hit",
                        "unmatched",
                        "outside",
                        "miss",
                        "next3",
                        "similar",
                        "near",
                    )
                ]
                for u in agg
            ],
        ),
        """3.8 的 34 个有图章有 28 个匹配成功，只有 13 个命中。下列 14 个章候选中已有人工选图，自动前三张与人工选图没有重合。表中列出全部 14 章。""",
        table(
            [
                "开始",
                "人工主题",
                "预测主题",
                "人工选图",
                "自动前三张",
                "去重前人选最高名次",
                "近似",
            ],
            [
                [
                    showtime(int(z["ref_start"])),
                    z["topic"],
                    z["ptopic"],
                    times(z["te"], z["pos"]),
                    times(z["te"], z["pred"]),
                    z["rank"],
                    "两秒内" if z["near"] == "1" else "视觉近似" if z["similar"] == "1" else "—",
                ]
                for z in readcsv(ROOT / "tables/chron_stress/causes.csv")
                if z["te"] == "3.8" and z["reason"] == "miss"
            ],
        ),
    ]
    return p
