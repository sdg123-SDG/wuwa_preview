"""Ablate generic writing conventions on top of the trained classifier. Never inspect entity lists."""

from common import *
from block_model import aligned, apply_links, C
from block_score import report, collect, summary, delta, old_predictions
from collections import Counter, defaultdict
from lexicon import norm, K
import re, unicodedata
from functools import lru_cache

RULES = [
    ("quantity", "数量", r"^[X×*]\d{1,7}$"),
    ("item", "奖励", r"^[一-鿿]{2,15}[X×*]\d{1,7}$"),
    (
        "timestamp",
        "日期",
        r"^(?:.*有效期至|(?:[A-Z]?)20\d\d[./年-]\d{1,2}[./月-]\d{1,2}|(?:\d{1,2}月)\d{1,2}日)",
    ),
    (
        "copyright",
        "无信息",
        r"^(?:.*(?:仅供展示|请以游戏|实际情况为准|RIGHTSRESERVED|KUROGAMES)|鸣潮)$",
    ),
    ("code", "兑换码", r"^[A-Z][A-Z0-9]{5,19}$"),
    ("costume", "服饰", r"^(?:全新|限定|新增)?(?:时装|服饰|服装)(?:上架|介绍|外观)?$"),
    (
        "ability",
        "角色",
        r"^(?:角色突破素材|技能升级素材|共鸣属性[\u4e00-\u9fff]{1,5}|武器类型[\u4e00-\u9fff]{1,5})$",
    ),
    ("kit", "武器", r"^(?:长刃|臂铠|迅刀|佩枪|音感仪)[·.、:—-].+$"),
    (
        "store",
        "联动周边",
        r".*(?:联名|礼盒|手办|周边|创意快闪|预售|门店|线下门票|旗舰店|联动套餐).*",
    ),
]
REG = [(a, CLASSES.index(b), re.compile(c)) for a, b, c in RULES]
GROUPS = {
    "quantity": ("quantity",),
    "item": ("item",),
    "counts": ("quantity", "item"),
    "formats": ("quantity", "item", "timestamp", "copyright", "code"),
    "details": ("quantity", "item", "timestamp", "copyright", "code", "ability", "kit"),
    "expanded": tuple(k for k, _, _ in REG),
}


@lru_cache(maxsize=200000)
def rule_match(s):
    q = unicodedata.normalize("NFKC", s).upper().replace(" ", "").strip("，,。！!「」『』·")
    for a, c, r in REG:
        if r.match(q):
            return a, c
    return "", -1


def flags(d):
    fr = [rule_match(s) for s in d["words"]]
    tag = np.array([k for k, c in fr])
    cls = np.array([c for k, c in fr], int)
    # An alphabetic string needs surrounding redemption/date cues.
    # screen max starts after 22 geometric features and the 17 link fields in the context array.
    near = d["near"][:, 22 + C : 22 + C + K]
    assert near.shape[1] == K
    trigger = (near[:, 4] > 0.5) | (d["env"][:, 4] > 0.1) | (d["env"][:, 2 * K + 5] > 0.1)
    tag[(tag == "code") & ~trigger] = ""
    tag[d["sub"]] = ""
    return tag, cls


def resolve(p, tag, cls, rule, weight=0.85):
    idx = np.flatnonzero(np.isin(tag, GROUPS[rule]))
    a = p.copy()
    a[idx] *= 1.0 - weight
    a[idx, cls[idx]] += weight
    return a


def test(mode):
    x = aligned(mode)
    tag, cls = flags(x)
    root = ROOT / "formats" / mode
    for v in VERS:
        z = np.load(ROOT / "kernels" / mode / (v + ".npz"))
        q = z["q"]
        out = {}
        for name in ["norm_light", "ridge_time", "fused_time", "norm_equal"]:
            p = apply_links(z[name], x["links"][q])
            out[name] = p
            for kind in GROUPS:
                out[name + "_" + kind] = resolve(p, tag[q], cls[q], kind)
        save(root / (v + ".npz"), q=q, train=z["train"], val=z["val"], **out)
    g = gold()
    allp, vs = collect("formats", mode, include_links=False)
    ds = {**old_predictions(g), **allp}
    result = {k: summary(g, p) for k, p in ds.items()}
    dump(root / "scores.json", result)
    dump(root / "valid.json", vs)
    save(root / "heldout.npz", ident=g["ident"], **ds)
    dump(root / "deltas.json", {k: delta(g, ds["old_960_static"], p) for k, p in ds.items()})
    diagnostics = {}
    for k, c, rg in REG:
        m = (tag == k) & (x["src"] != "bulk")
        diagnostics[k] = dict(
            hits=int(m.sum()),
            matched=int((x["y"][m] == c).sum()),
            by_class=Counter(CLASSES[j] for j in x["y"][m]),
        )
    dump(root / "support.json", diagnostics, True)
    print(
        mode,
        [
            (k, round(result[k]["end"], 4), result[k]["correct"])
            for k in (
                "norm_light",
                "norm_light_item",
                "norm_light_counts",
                "norm_light_formats",
                "norm_light_details",
                "norm_light_expanded",
                "validation",
                max(result, key=lambda k: result[k]["end"]),
            )
        ],
        flush=True,
    )


if __name__ == "__main__":
    for m in sys.argv[1:]:
        test(m)
