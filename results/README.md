# 公开结果索引

| 文件 | 单位 | 读取说明 |
| --- | --- | --- |
| [episodes.json](episodes.json) | 每期 | 时长、OCR 块、自动章节、配图、主题条目与事实数 |
| [segmentation.csv](segmentation.csv) | 每期 | `native_n` 为自动切点数，`budget` 为等量切点数，`old_hits` 与 `new_hits` 为同类命中 |
| [paired.json](paired.json) | 每期与九期汇总 | `raw[期号][指标]` 依次记录主方案与 FLAML，`rows` 保存均值、差、区间与方向 |
| [search.csv](search.csv) | 每个目标、每一折 | 训练验证样本量、维度、获选算法、参数与首次最佳轮次 |
| [automl.csv](automl.csv) | 每期 | 归类、主题、切点与排序对照。`natural` 为自动，`equal` 为等量，`two` 为每章两张 |
| [alignment.json](alignment.json) | 每期 | `d0`、`d1` 为重排前后配图到最近引用句的秒差。`timestamp`、`span` 分别统计同名代表帧与轨迹命中 |
| [forward_ocr.csv](forward_ocr.csv) | 3.4 至 3.8 | 仅用过去期数训练的文字归类 |
| [forward_segments.csv](forward_segments.csv) | 3.4 至 3.8 | 过去期数训练的主题、切点、同类边界和章数 |
| [forward_images.csv](forward_images.csv) | 五期汇总 | 不同历史训练范围、抽样、模型与每章上限下的选图指标 |

`paired.json` 中 `ocr` 为含漏框的 17 类 Macro-F1，`theme` 为自动切分后主题，`raw` 为逐秒主题，`boundary` 为自动边界 F1@10 秒，`equal` 为等量 F1@10 秒，`same` 为等量同类召回。`ref`、`two`、`web` 分别表示人工章、固定两张和自适应配图策略的 nDCG@3。`web` 的对照沿用 FLAML 每章两图，与自适应方案总张数相同。

按期分数与汇总计数应分开使用。`natural_both`、`equal_both` 是两侧主题都正确的同类边界计数，先主方案、后 FLAML。区间按九个期号配对抽样，包含模型开发期间反复观察过的期号。

`python -m wuwa results` 复算公开统计。持有原始工作区时，`python -m wuwa rescore` 会再从预测层核对。图形可用 `python tools/chart.py` 重建。
