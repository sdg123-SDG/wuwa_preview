"""Add a fixed, interpretable cue-to-name link to probabilities from the held-out neural classifier."""

import math
import re
import unicodedata

import numpy as np

# Category descriptors and program layout vocabulary only. No entity or episode names.
TOPICS = {
    "角色": r"(?:全新|新增|新登场|限定)?(?:共鸣者|角色)(?:介绍|展示|情报)?",
    "武器": r"(?:全新|新增|限定|五星|四星)?武器(?:介绍|展示|情报)?",
    "地区": r"(?:全新|新增|探索)?(?:地区|区域|场景|地图)(?:介绍|展示|情报)?",
    "活动": r"(?:全新|新增|限时|版本)?活动(?:介绍|情报|预告|一览)?",
    "系统/玩法": r"(?:新增|全新)?玩法(?:介绍|展示|情报)?",
    "服饰": r"(?:全新|新增|限定)?(?:服饰|时装)(?:介绍|展示|情报)?",
}


def normalized(text):
    return re.sub(r"[^一-鿿0-9A-Za-z]", "", unicodedata.normalize("NFKC", text))


def cue(text):
    for category, pattern in TOPICS.items():
        if re.fullmatch(pattern, text):
            return category
    return None


def eligible_names(words, headings, centers):
    candidates = []
    for j, word in enumerate(words):
        x, y = centers[j]
        if (
            j not in headings
            and 2 <= len(word) <= 26
            and re.search(r"[一-鿿]", word)
            and word not in ("鸣潮", "鳴潮")
            and "素材" not in word
            and not (0.30 < x < 0.70 and y > 0.875)
        ):
            candidates.append(j)
    return candidates


def get_links(texts, boxes):
    words = [normalized(t) for t in texts]
    headings = {i: cue(t) for i, t in enumerate(words) if cue(t)}
    if not headings:
        return []
    coords = np.asarray(boxes)
    centers = (coords[:, :2] + coords[:, 2:]) / 2
    candidates = eligible_names(words, headings, centers)
    options = []
    for i, category in headings.items():
        a = coords[i]
        ah = max(a[3] - a[1], 0.014)
        for j in candidates:
            b = coords[j]
            dx, dy = centers[j] - centers[i]
            hgap = max(b[0] - a[2], a[0] - b[2], 0)
            if 0 < dy <= min(0.14, 4.5 * ah + 0.025) and hgap <= 0.065:
                cost = dy / (ah + 0.02) + min(abs(dx), abs(b[0] - a[0])) / 0.075 + hgap / 0.05
                options.append((cost, i, j, category, "below"))
            if 0 < dx and -0.006 <= b[0] - a[2] <= 0.105 and abs(dy) <= ah * 0.65:
                cost = 1 + abs(dy) / ah + abs(b[0] - a[2]) / 0.065
                options.append((cost, i, j, category, "right"))
    used_heads, used_names, links = set(), set(), []
    for cost, i, j, category, kind in sorted(options):
        if i not in used_heads and j not in used_names:
            links.append((i, j, category, kind))
            used_heads.add(i)
            used_names.add(j)
    if not links and len(headings) == len(candidates) == 1:
        i, category = next(iter(headings.items()))
        links.append((i, candidates[0], category, "only_name"))
    return links


def combine(probabilities, links, classes):
    out = probabilities.copy()
    for _, target, label, _ in links:
        k = classes.index(label)
        out[target] *= 0.2
        out[target, k] += 0.8
    return out
