# 代码组织与数据接口

[首页](../README.md) · [运行指南](reproduction.md)

## 代码入口

[命令行](../wuwa/__main__.py) 接受一个工作区和一个任务。各模块通过结构化产物连接。训练时由 [workspace.py](../wuwa/workspace.py) 将版本库中按职责分组的代码放进独立运行目录，恢复旧模型依赖的模块名和相对目录。复制时检查同名文件冲突。不同实验在独立 Python 子进程中执行，避免导入同名模块和线程配置相互干扰。

| 工作 | 起点 | 核心逻辑 |
| --- | --- | --- |
| 分折与时间约定 | [contracts.py](../wuwa/contracts.py) | 下一期验证、逐章连续性、图文时间边界、上游摘要 |
| 声画与原始文字 | [inputs](../experiments/inputs/) | 音视频统计、OpenOCR 行识别、同屏关联 |
| 实验一 | [ocr](../experiments/timeline/ocr/) · [classification](../experiments/timeline/classification/) | 多尺度、跨帧读数、候选框对齐、轻量 SVM、上下文和小网络 |
| 实验二 | [reproduce.py](../experiments/timeline/reproduce.py) · [segmentation](../experiments/timeline/segmentation/) | 交叉预测、ASRF/TCN/GRU、三路切点、顺序先验与解码 |
| 文字与分章对照 | [ablations](../experiments/timeline/ablations/) · [evaluation](../experiments/timeline/evaluation/) | 归类开关、轻量部署、短章、像素及边界误差 |
| 实验三 | [run3.py](../experiments/keyframes/run3.py) · [supplement3.py](../experiments/keyframes/supplement3.py) | 训练任务图、阶段依赖、按时间向前回测 |
| 关键帧方法 | [features](../experiments/keyframes/features/) · [ranking](../experiments/keyframes/ranking/) · [allocation](../experiments/keyframes/allocation/) | pHash、采样扰动、学习排序、额外图片的边际价值与整期预算 |
| 选图应用 | [inference](../experiments/keyframes/inference/) · [evaluation](../experiments/keyframes/evaluation/) | 权重回放、按章首图排序、同秒与近似找回 |
| 预测新时期 | [chronology](../experiments/keyframes/chronology/) | 仅使用历史期训练、滚动验证与自动章匹配 |
| 自动对照 | [automl.py](../experiments/automl/automl.py) · [paired.py](../experiments/automl/paired.py) | 折内模型搜索、评分与配对重采样 |
| 网页生成 | [generate.py](../site/engine/generate.py) · [stories.py](../site/engine/stories.py) · [choice.py](../site/engine/choice.py) | 时间轨迹、摘要抽取、封面、看点和代表帧 |
| 页面展示 | [align.js](../site/static/align.js) · [app.js](../site/static/app.js) · [publish.py](../wuwa/publish.py) | 同名重排、离线搜索、原图核验与单文件输出 |

实验目录中的 `design` 保留研究阶段的方案选择和比较约束。文件名末尾的 `3` 表示实验三，旧计划和模型校验依赖这些名字。入口负责构建运行环境，单独从源码子目录启动某个历史脚本会缺少数据和导入路径。

## 四类记录

**时间单位**为整秒。章号从 1 起算，区间左闭右开。相邻章共享同一个边界值。秒号应和期号一起使用。同一章里的多条标题和事实可以指向不同秒。

| 对象 | 相对文件 | 关键字段 |
| --- | --- | --- |
| 文字块 | `deliver/vX.Y/blocks.jsonl.gz` | 每秒一行，含 `episode`、`second`、`blocks`。每个块含坐标、文本、识别分数、类别和两组分类分数 |
| 主题和切点 | `deliver/vX.Y/seconds.npz` | `raw`、`topic`、`cuts`、`probabilities` 与等预算的 `equal_topic`、`equal_cuts` |
| 章节和选图 | `ordered/vX.Y/chapters.json` | `index`、`start`、`end_exclusive`、`topic`、`seconds`、`backup_seconds` 和候选图排序 |
| 速览页 | `first/X.Y/{digest,edition,trace}.json` | 章节、摘句、事实、封面、看点、裁切参数、证据索引、程序和图片摘要 |

`category` 来自轻量方案，`ensemble_category` 来自融合方案。章内 `seconds` 按展示优先级排列，时间可以递减。每章 1 至 3 张，图片不得跨章。页面的 `end` 与上游的 `end_exclusive` 意义相同。摘要可以汇合同一主题下的多个章，引用句仍保留原始位置。

## 页面和研究指标共用一套选择逻辑

`site/static/index.html` 是打包模板。打包阶段注入按期索引、原始图片、样式、重排模块和粒子脚本。`tools/site_metrics.cjs` 加载同一份 `align.js`，以研究工作区里的摘要和封面记录回放选择。`tests/align.cjs` 用合成案例检查三件事：有可信证据时换图、封面占用时不复用、同名证据只有一帧时保留原图。

`site/engine/*_win.py` 负责可选的字形复核，读取显式传入的 JSON 路径，不包含服务器地址。字体投票使用 `font_input.py` 产物，角色复核使用 `review_input.py` 产物，缺字复核另传 `--gaps`。普通投票脚本的参数为输入与输出两个路径。两种拓扑复核在输入和输出之间再传对应投票文件。字形匹配会核对输入字节摘要，传输 JSON 时应保留原编码和换行。日常复验直接使用已保存的数值票据。

## 维护约定

- 主流程代码、模板、协议、无媒体的统计表和测试进版本库。模型权重、帧、用户标注、机器缓存与课程材料留在工作区。
- 增加实验时，先指定样本单位和比较基线，再把输入、阶段依赖和输出加入对应任务图。训练快照与评测过程分开保留。
- 修改方案后运行公开测试。涉及预测或网页逻辑时，用独立目录完成对应复算，明确记录结果变化，再更新公开汇总和图表。
- 修改数据时保留旧快照。切点、类别、候选图和时间原点必须一起核对。不要把已有九期的测试反馈用于声称外部验证。
