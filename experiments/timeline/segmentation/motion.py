"""Within-video recurrence, local change profiles and explicit caption/heading events. No labels."""

from common import *
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from timebase import *
from scipy.ndimage import minimum_filter1d, maximum_filter1d, gaussian_filter1d
from lexicon import norm
import re

MARKERS = [
    "欢迎|各位|大家好|问候|见面|直播间|又见面|见到大家",
    "下面|接下来|紧接|首先|先来|然后|接着|第一[个项位]|最后|再来|下一个|继续来",
    "此外|另外|除此|还有|与此同时|同时|再有|除了|再来说|不仅|当然",
    "以上|就是|到这里|告一段|完了|差不多|结束|讲到这|说完|看完|谢谢|感谢",
    "那么|好[的啦了]|那[就我]|接下|所以|因此|说到|回来|说起|刚才|聊完",
    "一起|来看看|看一下|了解|看一看|有请|请看|给大家|为大家|一起来|介绍|说说|聊聊",
    "预告|演示|画面|片段|短片|视频|PV|展示|先导|预览|实机|动画",
    "活动|玩法|奖励|福利|版本|更新|联动|优化|新[增的]|全新|开启",
    "从|获得|前往|通过|完成|之后|期间|可以|需要|如果|任务",
    "大家|漂泊者|我们|玩家|你们|各位|朋友|观众|小伙伴",
    "最后|期待|敬请|下次|再见|结束|希望|再会|拜拜|祝",
    "第二|第三|第一个|另一个|下一个|上半|下半|下[一期]|新一|重点|不同",
]
COMPILED = [re.compile(p) for p in MARKERS]


def recurrence(x, radii=(4, 12, 32)):
    q = normalize(x.astype("f4"))
    n = len(q)
    gram = q @ q.T
    aux = []
    for r in radii:
        # For a proposed boundary i, look for the best counterpart on the opposite side of the cut.
        block = np.zeros((n, r, r), "f4")
        t = np.arange(n)
        for a in range(r):
            before = np.maximum(0, t - 1 - a)
            after = np.minimum(n - 1, t[:, None] + np.arange(r)[None])
            block[:, a, :] = gram[before[:, None], after]
        x1 = block.max(2)
        x2 = block.max(1)
        aux.extend(
            (
                block.mean((1, 2)),
                block.max((1, 2)),
                x1.mean(1),
                x2.mean(1),
                (x1 > 0.82).mean(1),
                (x2 > 0.82).mean(1),
                x1[:, 0],
                x2[:, 0],
            )
        )
        del block
    for d in range(-50, 51):
        a = np.arange(max(0, -d), min(n, n - d))
        gram[a, a + d] = -2.0
    aux.extend((gram.max(1), (gram > 0.84).mean(1), (gram > 0.94).mean(1)))
    return np.column_stack(aux).astype("f4")


def changes(z):
    # Allow transition frames to be in between two persistent scenes.
    z = normalize(z)
    layers = []
    for r in (3, 8, 16, 32):
        a, b = prepost(z, r)
        for gap in (0, 3):
            left = moving(a, -gap)
            right = moving(b, gap)
            cosine = 1.0 - np.sum(normalize(left) * normalize(right), axis=1)
            dist = np.square(left - right).sum(1)
            layers.extend(
                [
                    cosine,
                    dist,
                    dist / (0.03 + window(dist, 24)),
                    cosine / (0.04 + window(cosine, 24)),
                ]
            )
    return np.column_stack(layers).astype("f4")


def strings(mode, v):
    talk, screen = read(ROOT / "timeline" / mode / f"{v}.json")
    z = dict(np.load(ROOT / "features" / mode / f"{v}.npz"))
    words = read(ROOT / "features" / mode / f"{v}.json")
    t = z["t"]
    x = z["local"]
    n = len(talk)
    screen2 = [[] for _ in range(n)]
    has = []
    dur = []
    for i, w in enumerate(words):
        word = norm(w)
        if z["sub"][i] or x[i, 10] < 0.58 or len(word) < 2:
            continue
        if x[i, 5] > 0.84 or (x[i, 5] < 0.18 and x[i, 4] > 0.69 and z["freq"][i, 0] > 4.4):
            continue
        if z["lex"][i, 10] or z["lex"][i, 30]:
            continue
        if x[i, 7] > 0.035 or z["links"][i] >= 0 or z["lex"][i, 9]:
            screen2[t[i]].append(word)
    header = [" ".join(dict.fromkeys(w)) for w in screen2]
    bar = []
    for ss in (talk, header, screen):
        markers = np.array([[bool(z.search(s)) for z in COMPILED] for s in ss], "f4")
        length = np.array([len(s) for s in ss])
        isnew = np.r_[False, [s != q for s, q in zip(ss, ss[1:])]]
        nonempty = length > 0
        new = nonempty & isnew
        counts = np.column_stack(
            (new, nonempty, length, np.log1p(length), np.r_[False, np.diff(nonempty) != 0])
        )
        bar.extend((counts, markers * new[:, None]))
    return talk, screen, header, np.column_stack(bar).astype("f4")


def task(query, recheck=None):
    threadpool_limits(limits=1)
    mode, v = query
    path = ROOT / "motion" / mode / (v + ".npz")
    if recheck is None and path.exists():
        return v, "cached"
    d = dict(np.load(ROOT / "timeline" / mode / f"{v}.npz")) if recheck is None else recheck
    with np.load(PREP / f"v{v}.npz") as q:
        x = q["x"]
    im = visual_input(v, len(x)).astype("f4")
    talk, screen, header, bar = strings(mode, v)
    rgb = x[:, :180]
    aud = x[:, 540:591]
    sub = rowhash(talk, 768)
    scr = rowhash(screen, 1024)
    hd = rowhash(header, 768)
    motion = np.column_stack([changes(a) for a in (rgb, aud, hd, scr, sub, d["layout"])])
    rec = np.column_stack([recurrence(a) for a in (rgb - rgb.mean(0), aud - aud.mean(0), scr, hd)])
    img = np.column_stack(
        [changes(im), changes(im - im.mean(0)), recurrence(im), recurrence(im - im.mean(0))]
    )
    cues = delta(bar, (4, 11))
    anchor = np.column_stack(
        (
            rec[:, [24, 51, 78, 105]],
            d["basic"][:, [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 17, 18, 19, 20, 21]],
        )
    )
    dynamic = np.column_stack(
        [op(anchor, size=k, axis=0) for k in (5, 17) for op in (maximum_filter1d, minimum_filter1d)]
    )
    result = dict(changes=motion, recurrence=rec, vision=img, markers=cues, extreme=dynamic)
    if recheck is not None:
        return result
    save(path, **result)
    return v, [a.shape[1] for a in (motion, rec, img, cues, dynamic)]


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=7) as pool:
        for a in pool.map(task, [(m, v) for m in sys.argv[1:] for v in VERS]):
            print(a, flush=True)
