"""Recalculate episode-weighted comparisons without third-party packages."""

import csv
from math import isclose
from statistics import fmean

from .contracts import ROOT, VERSIONS, Fold, read, require

METRICS = {
    "ocr": ("信息归类 Macro-F1", "rules_end"),
    "theme": ("主题 Macro-F1", "natural_F"),
    "boundary": ("切点 F1@10s", "natural_F10"),
    "raw": ("逐秒 Macro-F1", "second_F"),
    "equal": ("等量 F1@10s", "equal_F10"),
    "same": ("等量同类召回", "equal_S10"),
    "ref": ("人工章 nDCG@3", "ref_n3"),
    "two": ("固定两图 nDCG@3", "two_n3"),
    "web": ("速览 nDCG@3", "two_n3"),
}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_results(folder=ROOT / "results"):
    stats = read(folder / "paired.json")
    raw, summary = stats["raw"], stats["rows"]
    episodes = read(folder / "episodes.json")
    require(tuple(raw) == tuple(r["version"] for r in episodes) == VERSIONS, "期号或顺序有误")
    for field, total in dict(
        seconds=34315, blocks=267617, chapters=507, pictures=1014, entries=71, facts=616
    ).items():
        require(sum(x[field] for x in episodes) == total, field)
    auto = table(folder / "automl.csv")
    require(tuple(r["version"] for r in auto) == VERSIONS, "AutoML 期号不符")
    cuts = table(folder / "segmentation.csv")
    alignment = read(folder / "alignment.json")
    for version, ep, cut, page in zip(VERSIONS, episodes, cuts, alignment, strict=True):
        require(cut["episode"] == version == page["v"], "期号对齐出错")
        require(int(cut["native_n"]) + 1 == page["n"] == ep["chapters"], version)
        require(int(cut["seconds"]) == ep["seconds"], version)
        require(page["frames"] == ep["pictures"] and page["facts"] == ep["facts"], version)
        require(len(page["d0"]) == len(page["d1"]) == ep["entries"], version)
        for field, metric in (("theme","theme"), ("native_F","boundary"), ("new_F10","equal")):
            require(isclose(float(cut[field]),raw[version][metric][0],abs_tol=1e-8), field)
    for key, total in (("budget",477), ("same_n",327), ("old_hits",162), ("new_hits",246)):
        require(sum(int(x[key]) for x in cuts) == total, key)
    for key, total in (("d0",37), ("d1",61)):
        require(sum(d <= 5 for x in alignment for d in x[key]) == total, key)
    require(sum(x["sentences"] for x in alignment) == 137, "摘要句数")
    for name, field, expected in (("forward_ocr","end",0.5823), ("forward_segments","F",0.7962),
                                  ("forward_segments","F10",0.7440)):
        future = table(folder / (name + ".csv"))
        require(tuple(r["v"] for r in future) == VERSIONS[4:], name)
        require(round(fmean(float(r[field]) for r in future),4) == expected, field)
    configs = table(folder / "search.csv")
    pairs = {(r["test"], r["model"]) for r in configs}
    require(
        len(configs) == 36
        and pairs == {(v, m) for v in VERSIONS for m in ("ocr", "topic", "boundary", "rank")},
        "搜索记录缺失",
    )
    for row in configs:
        require(row["valid"] == Fold.for_test(row["test"]).valid, "搜索验证期不符")
        require(1 <= int(row["first_best_trial"]) <= 36, "搜索轮次不符")
    for key, (_, column) in METRICS.items():
        a, b = zip(*(raw[v][key] for v in VERSIONS))
        expected = summary[key]
        for i, (x, y) in enumerate(zip(a, b)):
            require(0 <= x <= 1 and 0 <= y <= 1, f"{key} 分数范围错误")
            require(isclose(y, float(auto[i][column]), abs_tol=1e-9), f"{key} 对照不一致")
            require(isclose(x - y, expected["by_episode"][i], abs_tol=1e-9), f"{key} 配对差错误")
        for k, value in dict(
            main=fmean(a),
            auto=fmean(b),
            diff=fmean(a) - fmean(b),
            up=sum(x - y > 1e-9 for x, y in zip(a, b)),
            down=sum(y - x > 1e-9 for x, y in zip(a, b)),
        ).items():
            require(isclose(value, expected[k], abs_tol=1e-9), f"{key} {k} 汇总不符")
    for key in ("natural_both", "equal_both"):
        require([sum(col) for col in zip(*(raw[v][key] for v in VERSIONS))] == summary[key], key)
    return summary


def show():
    scores = verify_results()
    print("9 期  ·  34,315 秒  ·  507 个预测章节  ·  1,014 张配图")
    print("主方案    FLAML     上升期数    评价指标")
    for key, (label, _) in METRICS.items():
        row = scores[key]
        print(f"{row['main']:.4f}    {row['auto']:.4f}       {row['up']}/9      {label}")
