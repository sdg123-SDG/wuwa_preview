"""Scope of the saved bundles and exact rerun instructions for the research server."""

from reportbase3 import *


def words():
    num = read(ROOT / "verification/numeric.json")
    audit = read(ROOT / "verification/input_replay.json")
    rel = read(ROOT / "verification/consensus_replay.json")
    enh = read(ROOT / "verification/enhanced_replay.json")
    ref = read(ROOT / "verification/ref_replay/manifest.json")
    inv = read(ROOT / "verification/environment.json")
    assert (
        num["all_exact"]
        and audit["complete"]
        and read(ROOT / "verification/published.json")["verified"]
    )
    serving = read(ROOT / "verification/serving.json")
    w = {k: r["weight_mb"] for k, r in serving.items()}
    d = ROOT.relative_to(PROJECT)
    py = inv["python"]
    a = read(ROOT / "verification/order_audit.json")
    p = [
        """## 从哪里开始""",
        f"""服务器工作目录是 {ROOT}。在已连接项目只读服务的浏览器打开 [选图结论](/docs/{page("main")}) 和 [原图与摘录](/docs/{page("gallery")})。网页依赖已有服务的 /docs 和 /frame 路径。本页没有启动网络服务或修改端口转发。""",
        """想看预算取舍可打开 dashboard/index.html。滑块有 1 到 3 张共九档。期号筛选支持单期和全部九期。右侧的首图对照固定为平均两张。数据与绘图代码均已内嵌，页面无需访问外网。跳转章节原图需保持项目目录结构。""",
        """浏览交互版要从能直接读取项目文件的环境打开对应的 index.html，保持它与 data/frames 的相对位置。可以筛选期号、主题、张数与需复核状态，展开备选图，按时间或机器识别的词检索。单独复制 HTML 会失去原图。只读文档中的时间链接可直接看原帧。""",
        table(
            ["版本", "目录", "每期权重均值", "内容"],
            [
                ("精简版", "release", f"{w['release']:.2f} MB", "一组树模型和配图建议"),
                (
                    "五组基础版",
                    "consensus",
                    f"{w['consensus']:.2f} MB",
                    "五组联合排序，按新增信息分配",
                ),
                (
                    "探索版",
                    "enhanced",
                    f"{w['consensus'] + w['enhanced']:.2f} MB",
                    f"五组排序加 {w['enhanced']:.2f} MB 的二轮分配",
                ),
                (
                    "首图优化版",
                    "ordered",
                    f"{w['consensus'] + w['enhanced'] + a['extra_mb']:.2f} MB",
                    "保留探索版选图，五套概率平均再排展示次序",
                ),
            ],
        ),
        """每期用对应的留出权重。大小只计算实验三推理所需的相关权重，按十进制 MB 统计，另需上游特征、原帧和项目环境。精简版忽略未启用的注意力分支。enhanced 依赖 consensus 的候选和排序。ordered 读取 enhanced 输出。四份可读结果都已导出，可直接查看。按同一套二轮模型改顺序时，可用每期目录内的 light_order.json，无需新增权重。full_order.json 表示完全独立地为三张图排序。网页使用的展开顺序记录在 chapters.json。""",
        table(
            ["输出文件", "用途"],
            [
                ("manifest.json", "每期模型、训练与验证来源、图数和校验信息"),
                ("v3.4/chapters.json", "按时间排列的预测章节、速览与备选秒数、三张图及画面信息"),
                ("v3.4/images.csv", "本期每个章的前三张及展示标志"),
                ("brief.csv", "九期速览的 1,014 行"),
                ("all_frames.csv", "九期含备选的 1,521 行"),
                ("index.html", "带筛选、文字检索、展开与原图查看的交互页"),
                ("weights/3.4", "测试 3.4 时的权重与清单，其他期按目录名类推"),
            ],
        ),
        """章节 index 从 1 起，start 从 0 秒起，end_exclusive 是排他终点。topic 是预测主题。review_no_picture 仅提示人工复核。seconds 是按排序展示的时间，backup_seconds 是剩下的备选时间。count 是该章展示数，candidates 是候选数。""",
        """images 中 rank 从 1 起，selected 表示当前选择。second 是该帧的整秒，file 为相对项目根目录的原图。frame 和 thumb 是原服务路径。pre_rerank_score 是去重前的章内排序分，不表示人工认可概率。screen_information 保留 OpenOCR 结果、框、识别分数、类别、类别分数和版面位置，均为机器输出。CSV 用 UTF-8 BOM，JSON 用 UTF-8。""",
        "## 从空目录复现",
        f"""使用项目已有 .venv，Python {py}，运行在 Linux CPU。软件版本见 verification/environment.json。需要同一套视频、逐秒原帧、人工快照、上游项目缓存和现有 Node.js。复跑从实验三开始，沿用实验一和实验二的九期留出输出。时间回测另按过去期数重训分类、切章和排序，沿用没有监督标签的画面文字识别结果。""",
        """以下命令在项目服务器运行。新目录名只能用 keyframes_recheck_ 后接小写字母、数字和下划线。已存在的目录会阻止新建，避免覆盖。默认不改既有网页。""",
        codeblock(f"""
cd {PROJECT}
P=.venv/bin/python
D={d}
NEW=keyframes_recheck_mytest01
export PYTHONHASHSEED=2026 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
$P "$D/reproduce3.py" "$NEW" --slots 52
$P "research/$NEW/supplement3.py"
$P "$D/compare_clean3.py" "$NEW" --extended
"""),
        """第一条 Python 命令仅复制代码、配置、协议和页面模板到新目录，随后执行 run3.py 的 45 个步骤。第二条执行时间回测、额外预算、评审和文档整理。第三条逐文件比较预测与表格，将比较日志写入发起目录的 verification。训练和复现均不要求下载模型或安装依赖。指定 52 个估计并发槽位供这台服务器使用，限制由调度器估算，实际线程数与依赖库有关。""",
        """同一份未改动的代码若意外中断，在相同 shell 接着运行以下命令。阶段日志在 logs 下。完成的阶段有同名 .ok 文件。变更代码、配置或输入后另用新目录。""",
        codeblock("""
$P "research/$NEW/run3.py" --slots 52
$P "research/$NEW/supplement3.py"
"""),
        "## 直接从权重回放",
        """以下命令面向已经复现完成的副本，依次重新生成精简版、五组版、探索版和首图优化版，写入该副本自己的输出。前置条件是实验一、实验二的缓存与本实验的秒级特征可用。核对输出时可在副本运行 check_published3.py。""",
        codeblock("""
R=research/$NEW
$P "$R/deploy_only3.py" --trees-only --jobs 9
$P "$R/deliver3.py" --jobs 9
$P "$R/viewer3.py"
$P "$R/deploy_consensus3.py" --jobs 9 --verify
$P "$R/deploy_allocation3.py" --jobs 9 --verify
$P "$R/ordered3.py" --jobs 7 --verify
$P "$R/check_published3.py"
$P "$R/audit_order3.py"
$P "$R/finalize3.py"
"""),
        """这些模型用于九期留出回放。新一期要先形成同样的每秒原图和 OCR 数据，再执行按历史训练的上游模型与选图模型。这些脚本只处理已配置的期号。""",
        "## 如何核验",
        f"""1. audit/survey.json 对原始标注、快照及上游输出记录了 {audit["prior_files_unchanged"]} 份文件摘要。verification/numeric.json 记录 {num["rows"]:,} 秒画面数值复算，verification/input_replay.json 对 {sum(e["all_blocks"] for e in audit["episodes"]):,} 个机器文字块及精简版候选原图做了检查。""",
        f"""2. verification/ref_replay/manifest.json 从权重载入 {sum(j["models"] for j in ref)} 个模型组件，核对 {sum(j["candidates"] for j in ref):,} 个参考候选分数。最大绝对偏差 {max(j["max_abs"] for j in ref):.2g}。五组自动排序最大绝对偏差 {max(j["max_absolute_error"] for j in rel):.2g}，二轮分配最大偏差 {max(j["error"] for j in enh):.2g}。选图次序与相应研究流程一致。""",
        """3. check_published3.py 从成品和原始记录重新计数，结果在 verification/published.json 和 audit_display.csv。audit_order3.py 单独核对首图优化版。manifest3.py 检查权重摘要、折划分、输入路径和文件完整性。页面生成时用 Node.js 做语法与模拟交互检查，没有运行真实浏览器的版式测试。""",
        """4. protocol.md 记录初始评价方式。first_plan.json、jitter_plan.json、consensus_plan.json 和 allocator_plan.json 记录对应选择。forward_plan.json、prospective_plan.json 与 chrono 开头的计划区分按时间做的初测、迁移与追加试验。tables/analysis、tables/controlled、tables/chronological、tables/chron_stress、tables/shift_context 与 tables/shortlist 中保留逐期明细。""",
    ]
    cold = ROOT / "verification/cold_run.json"
    last = ROOT / "verification/cold_extended.json"
    for prefix, status in (("首次独立复跑", cold), ("扩展复跑", last)):
        if status.exists():
            r = read(status)
            if r["passed"]:
                p.append(
                    f"""{prefix}在 {r["source"]} 执行，完成 {r["stages"]} 个主要步骤。逐字节核对 {r["nfiles"]:,} 份文件，包括 {r["groups"]["scores"]:,} 份模型分数、{r["groups"]["pred"]:,} 份预测和 {r["groups"]["tables"]} 份表格。范围和摘要在 verification/{status.name} 与对应 hashes 文件中。耗时、运行路径和非确定性序列化的模型容器不作逐字节判定。"""
                )
    p += [
        """每次核验只比较明确列入清单的文件。首次复跑时同步修订了分配器对不同总预算的检查。扩展复跑时补充了交付、页面和审计代码，保留逐项的修改轨迹。两轮复验均未读取主运行中训练好的实验三模型或其逐帧分数。对于不同的依赖版本或硬件环境，需要独立检查数值偏差。"""
    ]
    p += [
        "## 盲评记录",
        """单图评审在 review，甲乙分配对照在 review_pairs，首图对照在 review_first。三套材料均有 index.html 和 blank.csv，人工判断目前为空。页面不自动持续保存。可在服务器单独保存每位评审者的答案，保留原始 id 和表头。评审时隐藏 audit_only。三种表的评分各自执行，空白不作负例。""",
        codeblock("""
$P "$D/blind3.py" --assess "$D/review/blank.csv"
$P "$D/pairs_view3.py" --assess "$D/review_pairs/blank.csv"
$P "$D/order_review3.py" --assess "$D/review_first/blank.csv"
"""),
        """上面三条只示范读取原始空表，输出应为空白数。收集实际反馈后把文件参数替换为对应的评审者文件。""",
    ]
    return p


def main():
    paragraphs = words()
    doc("guide", "实验三文件索引、复现与核验", paragraphs)
    links = ["- [" + v + "](reports/" + page(k) + ")" for k, v in NAMES.items()]
    title = "# 实验三　按章节选择关键帧\n\n" + "\n".join(links) + "\n\n"
    (ROOT / "README.md").write_text(
        title + "\n\n".join(paragraphs).replace("](/docs/", "](reports/") + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
