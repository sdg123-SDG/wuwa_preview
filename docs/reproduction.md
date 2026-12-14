# 运行与复验

[首页](../README.md) · [项目总结](overview.md) · [接口图](architecture.md)

## 公开数据可直接运行

在仓库根目录执行以下命令。Python 3.11 以上版本的标准库足以检查结果、运行单元测试和重绘配对图。前端测试使用 Node.js，不需要安装 npm 包。

```bash
python -m wuwa --help
python -m wuwa results
python -m unittest discover -s tests -v
python tools/chart.py
node tests/align.cjs
```

`results` 对照逐期主模型、FLAML、自动切点、网页对齐和时间回测表，重新计算均值、配对差及上升期数。九期摘要数据保存在 [results](../results/README.md)。这些文件不能还原原片、训练集或逐帧模型输出。

## 已有研究工作区

以下命令用于持有本项目原始材料的 Linux 环境。`WUWA_HOME` 指向数据根目录，源码可单独克隆。若源码就在根目录下的 `project`，可省略环境变量。全局参数 `--workspace` 优先于环境变量，放在子命令之前。

```bash
export WUWA_HOME=/path/to/workspace
P="$WUWA_HOME/.venv/bin/python"
"$P" -m wuwa audit
"$P" -m wuwa smoke
"$P" -m wuwa rescore
"$P" -m wuwa site dist/all.html
"$P" -m wuwa site dist/3.8.html --episode 3.8
"$P" -m wuwa site dist/rebuilt.html --rebuild
```

| 命令 | 输入 | 验证内容 |
| --- | --- | --- |
| `audit` | 冻结清单、分章、选图、网页和报告原件，需 Node.js | 逐期测试与验证隔离、全秒覆盖、章内选图、上游指纹、文件摘要、前端重排 |
| `smoke` | 已有模型输入、人工快照与基础特征 | 展开训练计划，导入时序模型，重建 9,560 个参考候选并复核历史排序 |
| `rescore` | 冻结预测、FLAML 36 组原始记录与快照 | 重算数据分布、对照成绩、选图、配对差、渠道覆盖与事实回查，核对 6 份 JSON 和 4 张 CSV |
| `site` | 九期摘要、章界、选图、原始 JPEG 与来源指纹 | 先交叉核验时间轴与图片，再流式生成单文件 HTML |
| `site --rebuild` | 预测、原帧、OpenOCR、五份字体匹配缓存和原交付 | 从上游输出重做字幕行、视觉统计、重读、事实、封面、看点、摘要与重排，逐期与发布记录对照 |

`--episode` 只限定打包范围，`--rebuild` 仍先复核全部九期。脚本拒绝覆盖已有目标。完整网页约 193 MiB，建议在浏览器打开。重建过程的源代码摘要与旧版不同，核对 `trace.json` 时只排除 `engine`，其余字段和全部页面决策需相等。

整理版本在原环境的九期完整文件为 202,743,314 字节。SHA-256 为 `368baebf57717693aeafa1fd3e3be771df60f602f437e7bd567d2d412b501474`。该值对应带同名轨迹重排的完整页面。早期研究目录内的旧打包页没有这一步。

## 环境与输入

实测模型环境为 Linux x86-64、Python 3.13.12，时序训练默认使用 CUDA，选图和 AutoML 使用 CPU。Node.js 负责网页脚本复核。依赖版本记录在 [requirements.txt](../requirements.txt) 与 [requirements-automl.txt](../requirements-automl.txt)。原工作区的 AutoML 附加依赖单独置于报告目录的 `deps`。命令不会自动下载模型。大规模运行需使用匹配的硬件、驱动和缓存。

按已完成的九期实验复验时，工作区包含以下材料。

```text
workspace/
├── data/
│   ├── raw/  audio/  frames/  ocr/
│   ├── annotations/                       # topics/edit、ocr_info、keyframes
│   ├── datasets/                          # ds_task2_final_20261120、ds_task3_20261121
│   └── experiments/task3_phase2/          # 历史选图参照
├── models/openocr_mobile/                 # 检测、识别两个 ONNX 权重和字符表
├── research/
│   ├── asrf_from_raw_20261209/prepared/   # 逐秒基础声画统计与参考段
│   ├── progressive_ocr_20261209/           # 960 检测、历史预算与分类对照
│   ├── progressive_20261212/               # 1280 检测、训练特征、章界与分数
│   ├── keyframes_20261212/                 # 章内候选、排序权重、选图、回测
│   ├── shore_v2_20261212/                  # first、cache 及页面决策
│   └── course_report_20261212/             # bench/A36、复算原表、报告校验
└── 说明.md                                  # 期号与公开视频号对应表
```

公开代码覆盖已定义的九期实验。新一期需要单独建立逐秒输入、版本索引与仅用过去期数训练的权重。直接修改期号列表会改变留一协议，不能当成新版本的前向推理。

## 按模块复训

以下是耗时操作。每条命令使用未占用的新目录，保留独立脚本与日志。训练路径请放在工作区的原始数据、模型和历史实验目录之外。

```bash
"$P" -m wuwa train timeline runs/timeline-01
"$P" -m wuwa train keyframes runs/images-01 --slots 32
"$P" -m wuwa train automl runs/flaml-01
```

- `timeline` 使用 960、1280 两路基础识别，重新训练实验一与二的主方案。输出位于新目录的 `research/progressive_20261212/replications/replay`。流程末尾检查逐块结果、秒级数组、章节和指标，偏离冻结结果会触发差异检查。
- `keyframes` 接收工作区的实验一、二留出结果，重建实验三的 45 个主步骤，再运行时间回测、分配和首图评测。`--slots` 是并发估算值，至少为 26。日志位于新目录的 `research/keyframes_20261212/logs`。
- `automl` 在同一分折下重做 4 × 9 × 36 次验证，输出位于新目录的 `research/course_report_20261212/bench/A36`。自动搜索参考运行耗时，设备负载可改变搜索路径。核对原报告时使用 `rescore`。
- 这三条命令分别复训各模块。选图和 AutoML 沿用工作区冻结的上游特征，彼此不会自动替换训练产物。运行目录中有指向原工作区的符号链接，手工修改链接目标会影响原数据。需要保存一次研究结果时，请记录源代码提交号、折划分和输入摘要。

## 本次整理的验证范围

已运行公开结果复算、Python 与前端测试、原始归档校验、训练入口检查、候选集重建、预测重评分及网页重建。文件核验包括实验一二 242 项、原始输入 321 项、实验三扩展复验 7,250 项和代码配置 133 项，以及报告 8 项。各清单可能覆盖同一上游来源。

本次没有重训全部神经网络，也没有重新跑完 1,296 次搜索。历史独立训练的比较结果、日志和逐文件摘要由研究工作区保留。已完成的网页重建复用了五份 Windows 字形匹配数据，未分发系统字体。
