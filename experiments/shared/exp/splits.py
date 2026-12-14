"""按整期视频分组的切分（防止跨视频泄漏）。

协议（三个任务通用）:
  外层  留一期交叉验证 (Leave-One-Video-Out)：每期轮流当测试集，其余期作开发集。
  内层  只在开发集内部、按视频分组做 K 折，用来选超参数/平滑参数/特征集内的细节；测试期的任何信息（含标准化、PCA、TF-IDF 的拟合）都不进入内层。
  任何函数返回的“行下标”都来自 rows_in(video, vids)，同一期的所有行只会出现在同一侧。
"""

import numpy as np


def videos_of(video):
    return list(dict.fromkeys(np.asarray(video).tolist()))


def outer_folds(videos):
    """[(测试期, [训练开发期...]), ...]"""
    return [(v, [u for u in videos if u != v]) for v in videos]


def inner_folds(train_videos, k, seed):
    """在开发期里按视频分成 k 组；返回 [(内层训练期, 内层验证期), ...]。每个开发期恰好当一次验证。"""
    vs = list(train_videos)
    assert len(vs) >= 2, "内层分组至少需要 2 个开发期"
    rng = np.random.RandomState(seed)
    rng.shuffle(vs)
    k = max(2, min(k, len(vs)))
    groups = [vs[i::k] for i in range(k)]
    return [
        ([u for j, g2 in enumerate(groups) if j != i for u in g2], g) for i, g in enumerate(groups)
    ]


def assert_disjoint(train_videos, test_videos):
    both = set(train_videos) & set(test_videos)
    assert not both, f"训练期和测试期有重叠: {sorted(both)}"


def rows_in(video, vids):
    return np.flatnonzero(np.isin(np.asarray(video), list(vids)))


def eligible_videos(video, usable, min_rows, y=None, min_classes=1):
    """有足够可用标注行的期；分类任务还可以要求至少出现 min_classes 个类别。"""
    video, usable = np.asarray(video), np.asarray(usable, bool)
    out = []
    for v in videos_of(video):
        m = (video == v) & usable
        if m.sum() >= min_rows and (
            y is None or len(set(np.asarray(y)[m].tolist())) >= min_classes
        ):
            out.append(v)
    return out
