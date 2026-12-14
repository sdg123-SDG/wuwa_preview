"""Per-chapter pHash sampling shared by training and inference."""

MAX_CANDS = 36
CUT_TH = 10  # 与上一个入选帧的 phash 汉明距离 >= 此值才算“新画面”


def _ham(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def candidates(s, e, n, ph):
    """章节 [s,e) 内的候选帧：画面发生明显变化的帧；太少时补均匀采样；太多时均匀抽稀。"""
    e = min(e, n)
    keep, last = [], None
    for t in range(s, e):
        h = ph.get(t)
        if not h:
            continue
        if last is None or _ham(h, last) >= CUT_TH:
            keep.append((t, "切"))
            last = h
    if len(keep) > MAX_CANDS:
        step = (len(keep) - 1) / (MAX_CANDS - 1)
        keep = [keep[round(i * step)] for i in range(MAX_CANDS)]
    if len(keep) < 8 and e - s >= 16:
        have = {t for t, _ in keep}
        for i in range(8):
            t = int(s + (i + 0.5) * (e - s) / 8)
            if all(abs(t - u) > 2 for u in have):
                keep.append((t, "均"))
                have.add(t)
    if not keep and e > s:
        keep = [(s, "均")]
    return sorted(keep)
