"""Evidence-first extractive reader. Text is OCR material, only grouping and punctuation change."""

from headings import *

EXCLUDE = {"待机倒计时", "开场与主持", "结语片尾", "兑换码"}
SPEC = {
    "新共鸣者与武器": ("角色", "武器"),
    "唤取安排": ("卡池", "武器", "角色", "活动"),
    "版本活动": ("活动", "系统/玩法"),
    "服饰外观": ("服饰",),
    "系统优化": ("系统优化", "系统/玩法"),
    "主线任务与新区域": ("地区", "系统/玩法", "活动"),
    "剧情与世界观": ("地区", "系统/玩法"),
    "探索玩法与系统": ("系统/玩法", "地区", "活动"),
    "联动周边": ("联动周边",),
}
CUES = {
    "新共鸣者与武器": r"共鸣者|武器|属性|佩戴|形态|战斗|技能|星级|[四五]星|释放|使用|攻击",
    "唤取安排": r"唤取|复刻|返场|保底|限定|概率",
    "版本活动": r"活动|玩法|签到|副本|挑战|奖励|赠礼|参与",
    "服饰外观": r"服饰|外观|衣装|饰品|套装|上架",
    "系统优化": r"功能|优化|调整|界面|新增|支持|设置|提升|升级|开放|客户端",
    "主线任务与新区域": r"任务|主线|地图|区域|场景|前往|探索|地界|地区|揭开|章节|旅途",
    "剧情与世界观": r"潮汐任务|主线|故事|剧情|命运|任务|章节|冒险|第.{1,4}[幕章]",
    "探索玩法与系统": r"任务|地图|区域|探索|玩法|功能|开放|挑战|可以|通过",
    "联动周边": r"联名|联动|合作|携手|品牌|周边|展览|展会|发售|预售|企划|登场|手办|套装|礼包",
}

GENERIC = re.compile(
    r"^(全新|限定|新增|限时|特别|版本|更多|最新|角色|全新限定|常驻|复刻|活动|角色活动|武器活动|角色联动|武器联动|联动|全新常驻|全新限时|角色突破|技能升级|系统|商品化|最高|敬请|正式|即将|实装|游戏|关卡|地区|更多内容|决战|特别定制|周边|官方|道具|共鸣|七日|特别活动|限时签到|战斗|休闲|玩法|暂未|额外|常驻活动|培养)?(?:优化|战斗|情报|内容|活动|共鸣者|介绍|角色|探索|地图|等级|武器|场景|玩法|限定|唤取|能力|挑战|服饰|信息|决定|公告|任务|潮汐任务|材料|被动|属性|说明|机制|素材|标题|预览|详情|定制|更新|优化|奖励|系统|演示|兑换|规则|导航|联动|外观|区域|突破|上架|商城|常驻|技能|特色|返场|新地区|登录|技能升级|新角色|攻略|主线|地区|套装|服装|道具|周边|技能介绍|签到|专属|见面会|展示|活动唤取|版本|登场|商品|限定角色|活动任务|危行任务|情报站|时间|调整|互动|发售|上线|预告|期待|内容预告|播出时间|公开|未定|挑战活动|活动玩法|演出|活动规则|挑战任务|创意工坊|开启|支持|版本活动|升级|收集|角色展示|活动奖励|方法|商品化|活动入口|兑换码|特典|详情|获取|定制|回顾|外观展示)$"
)
META = re.compile(
    r"监修|制作中|敬请|开发中|具体以|实际效果|示意|客户端|实际为准|官方信息|扫码|二维码|参展|播出|商品化|发售|上架|预购|预约|预售|推出|售卖|预定|公开|制作决定|特别定制$|即将|公告|暂定|效果以|以最终|期间|登录|登陆|完成|活动时间|预计|转发|地址|详情|开启后|注意|界面|战斗演示|策划|请|展示|活动情报|资料|点击|获取|功能优化|友情提示|开放时间|正在|收到|超过|推荐|即刻|持续|将于|版本|立即|无信息|共鸣属性|武器类型|材料|突破素材|升级素材|等级|确认$|奖励$|情报$|原型$|答疑|售罄|收藏|报名|操作|活动详情|适用|立绘|票价|线下|线上"
)


def canonical(s):
    return (
        s.replace("『", "「")
        .replace("』", "」")
        .replace("“", "「")
        .replace("”", "」")
        .replace("【", "「")
        .replace("】", "」")
        .replace("《", "「")
        .replace("》", "」")
        .replace(",", "，")
        .replace(":", "：")
    )


def phrase(w):
    z = canonical(w).strip(" ·|!！+·「」()[]*-—.●■")
    z = re.sub("(?i)UP$", "", z).strip("「」")
    match = re.search("「([^「」]{2,19})」", canonical(w))
    if match and not re.search("[xX×+&]", z):
        z = match[1]
    z = re.sub(
        "(?:七日|限时|常驻|周年|预热|主题|区域|探索|系列|签到|挑战|网页|周年庆典|音乐|休闲|战斗|收集|委托|应援|留影|玩法|限时探索|限时战斗|限时签到|小游戏|联机|高难|周期|危机|情景)+活动$",
        "",
        z,
    )
    return z.strip("「」「| ·-:：")


def bad_name(s):
    if len(s) < 2 or len(s) > 20 or len(bare(s)) < 2 or not cjk(s):
        return True
    if GENERIC.fullmatch(s) or META.search(s) or s in ("鸣潮", "漂泊者", "活动", "新增优化"):
        return True
    return bool(
        re.search(
            r"^[也其将给和的为与向而已从但了把可在对这就当让或所却由到能有更还及都吗是]|[吧呢且已在从与可于和之将也其是了的有为但着等及就到得能还让]$|[，,。！？<>#;：]$|它|可以|玩家|大家|我们|还有|能够|自己|这样|这个|进行|更加|如有|可获得|包括|以下|一次|需要|不同的|达到|导致|了一个|即可|各位|游戏内|前往|[;，/、…※=]|一下|几位|好的|只能|成为|全都|持续|每次|一个|最新|安排|参加|该活动|您|目前|更好|进行|给予|也是|更多|通过|已经|才能|点击|欢迎|这是|合计|届时|不再|必须|全部|珍贵|另外|激活|每个|包含|之后|后续|数量|即可|仅供|在此|登记|帮助|^\d+[年月日]|[0-9]月\d|^第[一二三四五六七八九十0-9]+次",
            s,
        )
    )


def echo_name(s, subtitle):
    if not s:
        return 0.0
    n = bare(s)
    han = "".join(re.findall("[一-龥]", s))
    if len(n) > 1 and any(n in w for w in subtitle):
        return 1.0
    if han != n and len(han) >= 2 and any(han in w for w in subtitle):
        return 0.9
    if len(han) >= 4 and any(han[i : i + 4] in w for w in subtitle for i in range(len(han) - 3)):
        return 0.65
    return 0.0


from cards import banner_tags
from calibrate import review, role_re


def reward_review(q, fs, gifts):
    if not fs:
        return []
    code = [z for z in fs if z["type"] == "兑换码"]
    dates = [z for z in fs if z["type"] == "日期"]
    items = [z for z in fs if z["type"] == "奖励"]
    for key, g in gifts.items():
        j, prefix = key.split("/", 1)
        if int(j) != q["id"]:
            continue
        words = Counter(z[2] for z in g if z[2])
        if not words:
            continue
        word, f = words.most_common(1)[0]
        if f < 4 or f / len(g) < 0.75:
            continue
        support = [(t, i) for t, i, w, p in g if w == word]
        t, i = min(support, key=lambda z: (abs(z[0] - code[0]["t"]), z[0]))
        rep = dict(
            type="奖励", text=word, t=t, block=i, score=shorten(f / len(g)), support=f, review=True
        )
        hit = next((j for j, z in enumerate(items) if z["text"].startswith(prefix)), None)
        if hit is None:
            items.append(rep)
        elif items[hit]["text"] != word:
            items[hit] = rep
    return code + sorted(items, key=lambda z: (z["block"], z["text"])) + dates


def tracks(q, rows):
    out = []
    for row in rows[q["start"] : q["end"]]:
        if not row or row["p"] < 0.81:
            continue
        t = row["t"]
        w = canonical(row["text"]).strip("，。|· ■")
        if (
            not 2 <= len(w) <= 47
            or not cjk(w)
            or re.search("https|※|[*#_=]|请以|仅供|最终品质|客户端为准", w)
        ):
            continue
        if out and t - out[-1]["end"] <= 2 and similar(out[-1]["text"], w) > 0.78:
            r = out[-1]
            r["end"] = t
        else:
            r = {"text": w, "t": t, "end": t, "items": []}
            out.append(r)
        r["items"].append((w, row))
    for r in out:
        counts = Counter(x[0] for x in r["items"])

        def quality(z):
            w, b = z
            return (
                b["p"]
                + 0.025 * min(4, counts[w])
                + 0.07 * (w.count("「") == w.count("」"))
                + 0.006 * min(30, cjk(w))
                - 0.17 * bool(re.search("[■<>【】\\[\\]]", w))
                - 0.002 * b["pad"]
            )

        w, row = max(r["items"], key=quality)
        r.update(text=w, p=row["p"], keys=row["keys"], n=len(r.pop("items")))
    return out


def profiles(q, ls):
    out = []
    for j, part in enumerate(ls):
        m = role_re.fullmatch(part["text"])
        if not m:
            continue
        if not m[1]:
            if (
                j == 0
                or not re.fullmatch("[一-龥·]{1,8}是一[名位]", ls[j - 1]["text"])
                or ls[j - 1]["end"] < part["t"] - 2
            ):
                continue
            p = ls[j - 1 : j + 1]
        else:
            p = [part]
        w = "".join(z["text"] for z in p)
        if not re.search("是(一?[名位])", w):
            continue
        for k in range(j + 1, min(len(ls), j + 3)):
            tail = ls[k]["text"]
            if ls[k]["t"] - part["end"] > 7:
                break
            if not re.fullmatch("使用(?:的?武器是[一-龥]{2,4}|[一-龥]{2,4}作为武器)", tail):
                continue
            p.append(ls[k])
            w += "，" + tail
            break
        out.append(
            dict(
                text=w,
                t=p[0]["t"],
                end=p[-1]["end"],
                source=[k for z in p for k in z["keys"]],
                cue=3,
                action=1,
                match=1.0,
                base=1.35,
                profile=True,
            )
        )
    return out


def linked_sentences(q, rows):
    """High-precision clause pairs and grounded setting descriptions.
    Punctuation may be restored. No words are generated."""
    out = []
    p = q["topic"]
    if p not in ("服饰外观", "探索玩法与系统", "主线任务与新区域", "剧情与世界观", "版本活动"):
        return out

    def emit(parts, w, rank):
        if not 8 <= len(w) <= 55 or re.search(
            r"[■□!?！?？吗吧啊哦呢#\[\]]|敬请|想必|谢谢|希望大家", w
        ):
            return
        if min(x["p"] for x in parts) < 0.9 or sum(x["n"] for x in parts) < 2:
            return
        if w.count("「") != w.count("」"):
            return
        if bare(w) != bare("".join(z["text"] for z in parts)):
            return
        w = re.sub("^(同时|没错|是的|另外)(?=[一-龥])", r"\1，", w)
        out.append(
            dict(
                base=rank,
                text=w,
                t=parts[0]["t"],
                end=parts[-1]["end"],
                source=[k for z in parts for k in z["keys"]],
                cue=1,
                action=1,
                match=1.0,
                linked=True,
            )
        )

    terms = [s for f in q["facts"] for s in re.split("[·：、]", f["name"]) if len(s) >= 2]
    for i, row in enumerate(rows):
        a = row["text"]
        if p in ("主线任务与新区域", "剧情与世界观", "探索玩法与系统"):
            if (
                any(t in a for t in terms)
                and not re.search("^(?:名为|叫做|位于|坐落|正是|被称为|是一|也就是|即是)", a)
                and re.search(
                    r"并非|名为|位于|坐落|叫做|被称为|即是|隶属于|是一[座片处所条]|正是|是一[个种]",
                    a,
                )
                and not re.search(
                    "^(?:也|这就|也就是|还|嗯|刚刚|你|我|没错|而且|但|不过)|[所在的了]$|可以|或许|其实|以前|有可能|没想到",
                    a,
                )
            ):
                emit([row], a, 0.75)
        if i + 1 == len(rows):
            continue
        other = rows[i + 1]
        b = other["text"]
        if not 0 < other["t"] - row["end"] <= 2:
            continue
        if (
            p == "服饰外观"
            and re.search("饰品|服饰|装扮|套装|涂装|时装|挂件|外观", a)
            and a.endswith("」")
            and re.match("^(?:和|与|以及|、|还有)", b)
            and re.search("上架|登场|推出|上线|开放", b)
        ):
            w = a + b
            for label in terms:
                w = re.sub(
                    "「" + re.escape(label) + "(?=也?将|即将|同时|预计|同步|上架)",
                    "「" + label + "」",
                    w,
                )
            if len(QUOTES.findall(w)) >= 2 and len(w) < 42:
                emit([row, other], w, 1.04)
        if p in ("探索玩法与系统", "主线任务与新区域", "剧情与世界观"):
            if (
                re.fullmatch(r"在\d+\.\d+版本(?:更新后|中|期间)?", a)
                and re.match("^(?:我们|漂泊者|玩家|各位漂泊者)(?:还|也)?(?:将|会|可以|能够)", b)
                and re.search("遭遇|遇到|遇见|挑战|进入|前往|抵达|使用|解锁|迎来", b)
                and re.search(
                    "敌人|地图|区域|玩法|功能|挑战|方式|活动|角色|地区|机制|关卡|装备|模式|场景|系统",
                    b,
                )
                and complete(b)
            ):
                emit([row, other], a + "，" + b, 0.79)
            if (
                a.endswith("」")
                and QUOTES.search(a)
                and re.search("敌人|首领|角色|玩法|系统|挑战|活动|副本|区域|怪物|关卡", a)
                and re.search("^(?:将|也将|将在|即将|会在|现已)", b)
                and re.search("挑战|开放|开启|迎来|加入|推出|登场|解锁|上线", b)
                and complete(b)
            ):
                emit([row, other], a + "，" + b, 0.91)
    return out


def named_intro(q, decls):
    if q["topic"] != "新共鸣者与武器":
        return
    for z in decls:
        if q["start"] <= z["t"] < q["end"]:
            return z


def exclude_tag(z, topic):
    name = z["name"]
    if re.search(
        "没错|这里|觉得|有趣|将在|后续|好看|活动内|玩家|界面|更多|正在|[，。■☆\\]【】\\[《》]|^[\\d.：]+|全量|预计|有机会|参与|届时|体验$|^不同|^部分|新增$|开放$|^PC端|^资源的|^游戏内|版本更新|^先行|全新常驻|^专属|^第.次|大放送|^[在与和并]|^于.*期间|开启|^全新|^特典|^维护",
        name,
    ):
        return True
    if name in (
        "游戏",
        "下载",
        "攻略站",
        "主题场景",
        "战斗场景",
        "功能",
        "探索体验",
        "主题活动",
        "特别合作",
        "联动情报",
        "活动内容",
        "加倍",
        "合作",
        "纪念",
        "奖励",
        "开启时间",
        "活动参与",
        "商品化",
        "正面",
        "详情",
        "制作",
        "地区展示",
        "持续更新",
        "更多内容",
        "七日签到",
        "限时礼包",
        "联动活动",
    ):
        return True
    if not z["echo"] and not z["text"].endswith(" UP") and (z["support"] < 6 or z["score"] < 0.55):
        return True
    if (
        not z["echo"]
        and not z["text"].endswith(" UP")
        and topic
        not in (
            "新共鸣者与武器",
            "服饰外观",
            "版本活动",
            "主线任务与新区域",
            "联动周边",
            "探索玩法与系统",
        )
    ):
        return True
    if topic == "唤取安排" and not z["text"].endswith(" UP") and z["echo"] < 0.90:
        return True
    if topic == "系统优化" and (
        len(name) < 3
        or (
            re.search("^(开启|设置|全量|下载|显示|资源包|部分|当前|快速|更新)", name)
            and not z["echo"]
        )
    ):
        return True
    if len(name) < 3 and not z["fit"]:
        return True
    return False


def coherent(w, strict=False):
    if re.search(
        r"^(?:经过|另一方面|除此之外|其次|以上就是|一般来说|答案|有所|包括|为了|还想|与.{0,16}一起参与|谁会|其实|当然|是不是|除非|特别是|不论|好在|各位|再次|小伙伴|一定|期待|或者|那么|原来|额外|做到|满足|比如|也不要|比如说|全部|准备|针对|有关|一共|这也是|除此|完成相关|已经|更多的是|接下来|如果|总之|还有呢|具体的)|(?:的基础上|的情况下|时刻|的前提下|之间|准备就绪|内容了|参与活动|一起|而且|还会|获得的|更多的|开始前|的发|相关信息|等内容|发行的|的地点|的机会|的情况下|的过程中|的故事|带来全新的|前往|领取奖励后|的声|由此|带来了|以及|英雄们|发挥|所需材料|不断|掌握|参与方式|的细节|都将|一种|就会|通过|兑换|再度|陪同|手段|的时候|入口处|调整为|一起来|带来|了进行|也就是|在这里)$|了了|了(?:完成|活动|进入|这次)|遇到的|遇见的|以便|所有人的",
        w,
    ):
        return False
    if re.search(
        r"[■●□◆…|=+*△▽★/\\\[\]]|的话$|游戏中$|活动内$|活动中$|系统里$|内容中$|活动界面$|^在此|^为每|^我[也们]?|^说起来|^如今|^他[也的]|^她们|^他们|^我们|^那|^怎么|^好像|^没错|^大家|^特别是|^接着|^作为|^本身|^正是|^与.{1,6}(?:角色|饰品|一起|推出)|这不|^尊敬|^这些|^那么|^从而|^已经|^至于|^先从|^还有|^让我们|^她的|^刚才|^就像|^谢谢|^与此同时在此|^不过|^这个|^其中|^(?:通过|完成|参与|在).+(?:页面|区域|活动|界面|手中|版本中|当中|期间|之中|深入|页面中|之内|里|之时|的目标|的任务|相关信息)$|(?:介绍|预览|即将|和|为了|同样|出售的|活动内|围绕|受到|所需|与|来到了|的事情|的样子|说到|会给|就是|获取|领取|抽取|选择|开放了|的同时|推出了|可以获得|获取了|了一个|给大家|提供|进行|语音|新的|对应|新增|出现了|就是|设定为|进行一次|展开|完成了|的所有|可以通过|各位|或者|任务时|某个|比如说|的一个|每一|各种|中将|可得|挑战时|期间|拥有|带来|可以在|免费获取|开始后|优化了|包括|具体|之一|分别为|需要|根据|我们|介绍了|支持|希望|开展|如下)$",
        w,
    ):
        return False
    if re.search(r"^(?:本次|这次|此次).{0,6}不仅", w) and not re.search(
        "同时|也会|还|而且|而是", w
    ):
        return False
    if re.search("^(?:参与|参加|快来参与|完成|进入).{1,26}」$", w) and not re.search(
        "可得|开启|获得|可领|可解锁|将于", w
    ):
        return False
    if re.search(
        "^(?:在|当|本次|作为|收集|随着|通过|参与|完成|活动期间|根据|加入|登陆|前往|选择|使用|通过|第[一二三四五六七八九十]|进行|首次|达到|每当|抽取|进入|利用|即将|兑换|打开|登录|挑战|探索|漂泊者在)",
        w,
    ) and not re.search(
        "将|可以|即可|会|解锁|开放|开启|上线|上架|生效|登场|可[^以]|获得|领取|支持|新增|调整|优化|提升|限时开放|能够|推出|来到|见面|有机会|加入了",
        w,
    ):
        return False
    if re.search(
        r"(?:通过|可以在|可通过|可以通过|能够在|可在|当|完成|提供的|利用|预计在|将于|仅需|购买后|参与|在本次|来到|介绍一下|进入|在活动|开启的|将要|带来|在当前|作为|在这个|在新版本|想要).{0,14}的?「[^」]{2,20}」$",
        w,
    ) and not re.search(
        "领取|开启后|解锁|推出|获得|迎来|上架|开放|加入|名为|可得|发布|切换|扮演|购买|新增|限时发售",
        w,
    ):
        return False
    if (
        re.search(
            r"(?:可通过|可以通过|可以在|可在|就能在|也将在|即可在|由|通过|使用|只要|需要|受到|启动).{0,13}(?:装置|物品|区域|玩法|效果|调整|按钮|功能|模块|广场|模式|能力|道具|界面|活动|图标|选项|套装|力场|商店|内|之间|地点|仪|器|更新后|期间|里|场景|兑换|入口)$",
            w,
        )
        and "新增" not in w
    ):
        return False
    if re.search(
        r"^(?:快来|可以说|看起来|在这里|就是|使得|颇有|这次的|起来|别忘|这就|一定|一起|这样|你|所以|到底|一切|成为了|别的|好像|已经|说起来|全都|大概|想要|系在|不仅|哪怕|而且|总之|只有|可通过|参与活动完成|参与活动.{1,6}可以|与.{1,10}一起|此时|每个|从中|目前|那么|由此|这时|通过以上|下一个|这些|那就|说起)",
        w,
    ):
        return False
    if re.search(
        "^在.*的.*(?:内容|日子|玩法|高难|挑战|角色|活动|任务|身影|探索|冒险|福利|大家|」)$", w
    ) and not re.search(
        "可获得|上架|迎来|将开启|新增|将开放|会开启|可领取|可获取|可以选择|将带来|推出", w
    ):
        return False
    if strict:
        if re.search(
            r"^(?:将|则|即可|可以|可获得|会在|还将|或者|等|此外|届时|如果|正如|其中|而|已经|也会|应|对此|这也|通过以上|类似|接下来|之后|对于|一起|接着|本次还|除了|这些|第一个|其[余他]|就|让|还有|它|与|其一|当|借由|她|他|进而|这一|有了|在其中|就会|确实|同时|一旦|为其|为大家|可能|想必|随着|是|对了|首先)",
            w,
        ):
            return False
        if re.search(
            r"角色的|即将与大家|介绍一下|她的|他的|它的|不仅|画面中|合作推出的|可以看到|从中|参与活动.{1,4}可|预告|伴随着|活动的|场景中|的细节|体验到|共同探索|从而|可以利用|配合|提到|可以调查|看到了|^参与活动|^看到|新的变化|来感受|[0-9]等|希望|进一步了解|部分内容|好像|拥有了|和大家|一起看看|的伙伴",
            w,
        ):
            return False
        if re.search(
            r"(?:^在.*|^当.*|^收集.*|^如果.*|^参与.*|^进入.*|^通过.*|^完成.*|^前往.*|^特别.*)(?:中|时|后|下|里|目标|磁场|任务|功能|范围|界面|期间|了|角色|手续|道具|挑战|区域|活动|完整的|的机会|内容|仪器|选择|位置|物体|物品|顾问|条件|部位)$",
            w,
        ) and not re.search(
            "解锁|可得|可领|将新增|可获取|可以获得|将开放|新增|推出|上架|将开启|达到|调整|支持|提升",
            w,
        ):
            return False
    return True


def tags(q, stats, lines, background):
    topic = q["topic"]
    if topic in EXCLUDE:
        return [], []
    groups = defaultdict(dict)
    sub = [bare(r["text"]) for r in lines]
    quoted = {bare(w) for z in lines for w in QUOTES.findall(z["text"])}
    for t, bs in stats:
        for b in bs:
            if (
                b["layout"] != "版面文字"
                or b["p"] < 0.82
                or b["k"] in ("版本名", "兑换码", "日期", "数量")
            ):
                continue
            w = canonical(b["w"])
            if len(w) > 26:
                continue
            name = phrase(w)
            up = bool(re.search("UP[!！]?$", w, re.I))
            if bad_name(name) or name in background:
                continue
            x, y, r, u = b["box"]
            height = u - y
            if height < 16 or y > 640 or len(name) > 16:
                continue
            # Require support from the block classifier or from an independent subtitle track.
            match = echo_name(name, sub)
            typefit = b["k"] in SPEC.get(topic, ())
            if not typefit and not (
                match and (b["k"] not in ("无信息", "其他重要") or height >= 28)
            ):
                continue
            if not typefit and len(name) < 3 and not up:
                continue
            if (
                not up
                and len(name) == 2
                and not match
                and topic not in ("新共鸣者与武器", "服饰外观")
            ):
                continue
            if not match and len(name) > 10 and "·" not in name:
                continue
            if not match and (
                re.search("^[一名是新全其]|^第.{0,4}次|[一有人的在]$", name) or not typefit
            ):
                continue
            qual = b["p"] * 0.55 + 0.20 * b["conf"] + 0.15 * bounded(height / 54) + 0.10 * typefit
            item = (qual, b, match, typefit, up)
            if t not in groups[name] or groups[name][t][0] < qual:
                groups[name][t] = item
    ranked = []
    for name, g in groups.items():
        n = len(g)
        t = max(g, key=lambda t: g[t][0] + 0.07 * (t in q["frames"]))
        _, b, match, fit, up = g[t]
        if n < 2 and not (match and b["p"] > 0.95):
            continue
        height = mean([z[1]["box"][3] - z[1]["box"][1] for z in g.values()])
        typed = sum(z[3] for z in g.values()) / n
        prob = mean([z[1]["p"] for z in g.values()])
        isquote = bare(name) in quoted
        if not match and (n < 4 or prob < 0.91 or height < 20 or typed < 0.6 or b["conf"] < 0.56):
            continue
        if not (fit or isquote or up or match >= 0.9):
            continue
        if (
            not match
            and not up
            and not ("「" in b["w"])
            and len(name) <= 3
            and topic != "新共鸣者与武器"
        ):
            continue
        if not match and topic == "联动周边" and len(name) < 4:
            continue
        if not match and topic == "唤取安排" and not up and "唤取" not in name:
            continue
        nw = bounded(1 - abs(len(name) - 5) / 13)
        score = (
            0.20 * match
            + 0.09 * isquote
            + 0.13 * bounded(height / 54)
            + 0.11 * typed
            + 0.08 * prob
            + 0.08 * b["conf"]
            + 0.09 * bounded(math.log1p(n) / 3.2)
            + 0.08 * (t in q["frames"])
            + 0.07 * nw
            + 0.07 * (up or "「" in b["w"])
        )
        if score < 0.46 and not match:
            continue
        typ = b["k"] if b["k"] not in ("无信息", "其他重要") else "画面文字"
        ranked.append(
            dict(
                type=typ,
                text=name + (" UP" if up else ""),
                name=name,
                t=t,
                block=b["index"],
                score=shorten(score),
                support=n,
                echo=match,
                span=[min(g), max(g)],
                fit=fit,
            )
        )
    ranked.sort(key=lambda z: (-z["score"], z["t"]))
    keep = []
    for r in ranked:
        if any(
            similar(r["name"], k["name"]) > 0.68 or bare(r["name"]) in bare(k["name"]) for k in keep
        ):
            continue
        if len(keep) >= 1 and r["score"] < 0.57 and r["echo"] == 0:
            continue
        keep.append(r)
        if len(keep) >= 4:
            break
    return keep, ranked


ACTION = r"开启|上线|解锁|获得|领取|公布|开放|提供|可在|进行|持有|可以|使用|可以在|新增|增加|新加入|优化|登场|可通过|可获得|推出|召唤|触发|上架|支持|联动|提升|实装|恢复|调整|可从|完成|参加|参与|体验|发售|发动|造成|具备|释放|出现在|复刻|适配|更换|攻击|进入|展示|探索|免费|提供|升级|切换|宣布|带来|可使|扮演|接受|累计|选择|可领取|生效|开始|结束|登陆|抽取|揭晓|解锁|启用"
PRED = re.compile(
    ACTION
    + r"|是|将|可|能|为|有|会|以|遇到|作为|来自|需要|成为|负责|前往|拥有|包含|属于|负责|遇见|名为|没有|坐落|被|踏上|揭开|来到|带领|潜入|通过|展开|出现|指向|召集|叫做|分为|增加|名叫|携手|加入|来到|前往|看到|受到|成为|帮助|经历|陪伴|代表|呈现|处于|变化|特性|穿着"
)
TRAIL = re.compile(
    r"(?:并且|以及|或者|通过|为了|可以|能够|那么|有着|也将|还将|作为|一些|一名|一个|新的|有关|怎么|其中|这次|有关|其他|之前|之后|以上|所有|这个|这位|这些|如果|可能|需要|希望|以下|这里的|开启了|包括|刚才|将会|进行|还会|即将|不但|不仅|获得|两位|之间|之中|除了|比如|还有|关于|介绍|从而|等等|针对|分别|帮助|部分|对应|使用|带来|给大家|无论|提供|相关|让大家|大家|时候|以后|方面|延续|一[套份些件段款位种名个场只辆张次枚]|[从向和与于的是有会将让到在为把被或及且并由叫给跟使可对]|[、，：:，·])$"
)
FILL = re.compile(
    r"感谢|谢谢|刚才|接下来|大家好|让我们|可不要|欢迎|请问|那么|大家注意|分享一下|再见|期待|话不多|记得|看看|怎么样|听起来|能否|是不是|怎么|什么|再次欢迎|如果说|各位|怎么样|朋友们|不要错过|说到|主持人|一起来|这边|感兴趣|麻烦|还记得|敬请|我觉得|很好奇|请大家|首先|其实|留意|不知道|想到|是不是|请看|请漂泊者|似乎|希望|我想|请观看|[吗吧啊呀哦嘛啦呢]|有没有|我们今天|[?？*#※]|版本PV|完整内容|原来如此|后续公告|可以帮助"
)
WEAK_START = re.compile(
    r"^(?:大家|当然|那么|或者|就是|所以|而且|好[的了]|同时|不仅|不过|还有|其中|还有|另外|那么|有了|例如|这里|特别是|然后|关于|既然|通过这种|没错|这样|我们|我也|如果|对此|这也|对了|而|之后|确实|过去|相信|但是|也就|现在|你|他[们的]|她们|它|此外|以及|只有|还是|还是说|刚|也会|则是|在这里|继续|并且|也将是|除了|除此|正如|前面|随着|还有|看到|回到|再来|由于|对于|无论|会不会|能够|因此|没想到|除了|顺便|从而|还可以|应该|主要是|比如|因为|随之|让大家|相应的|出现的|一[名个件位套些段条种]|[将可也且就并让却但与或的而在给]|是的)"
)


def complete(w):
    if TRAIL.search(w) or re.search(
        r"[？!?！~#…]|[儿吗吧呢哦呀]$|第[章节幕]|[一-龥]了了|[.]{2}|能够$|一[二三四五]$|[(）\(]|[<>]|[一-龥][，：]$",
        w,
    ):
        return False
    if re.search(
        r"^(?:并|而且|或者|以及|此外|由此|为此|像是|这一次|再次|比如|没有|只要|如果|有了|可以看到|特别是|你们|请|的|要么|还有|包括|那么|刚才|同时|无论|由于|或者|以及|此外|这一|那个|不过|但是|那些|当然|之前|还有|除此|以及|就是|至于|给大家|非常|除了|即|像|接着|却|还有|因为|也将|并且|对于|都|也|获得|和|及|还会|比如|相信|还有|一个|到|来到的|成为了|通关|一直|会在|一些|没有|却)",
        w,
    ):
        return False
    if w.startswith(("在", "当", "通过", "每当", "若", "只需", "随着", "基于")) and not re.search(
        ACTION + "|将|可[以在获得]|已经|还能|都会|会有", w
    ):
        return False
    if re.search(
        r"(?:时|消息|即将|只需|共鸣者的|信息|之后|条件下|的时候|中的|过程[中里]|内的|要求下|的同时|版本更新后|的故事|的角色|的版本|方面|所需|的机会|的内容|的伙伴们|为了|的朋友们|之[后前间])$",
        w,
    ):
        return False
    if w.endswith(("后", "下")) and re.search("^当|^在|时|期间|完成|活动|期间|版本|进入", w):
        return False
    if re.search(
        r"(?:将|还会|可|会|是|能|在|还将|将于|新增|通过|版本|遇到|使用|通过|开放|开启|之后|即将|已经|活动中的|[于与向到])「[^」]+[」]$",
        w,
    ) and not re.search(ACTION + "|是|为|出现", w):
        return False
    return True


def join(left, right):
    # Grammar only. Do not concatenate two complete utterances merely because they are adjacent.
    if re.search(
        "^(?:请|好的|那么|其次|刚刚|没错|对了|比如|谢谢|确实|另外|这些|此外|所以|以及|也请|大家|除了|这种|它是|我们|还有|这次|这位|接下来|当然)",
        right,
    ):
        return None
    if left.endswith(("。", "！", "？", "?", "!")):
        return None
    if re.match(
        r"^(?:将(?:于|在|会|同步|正式|和|与|为|于|对|开启|上线)|即将|现已|已经|也将|还将|会在|会与|即将在|可通过|可在|可以在|同样会|同步|正式|也会在|可获得|预计|上线|开启|登场|全新上线|上架|现可|将开放|也将于|可于|也会|将[以亮更带随推]|均将|都将|都可|都会|即可|[是为有](?:一|本|全|由|最|新|第|此次|来自))",
        right,
    ):
        if (
            re.search(ACTION + r".{0,4}$", left)
            and complete(left)
            and not re.search("后$|时$|中$|期间$|唤取$|活动$", left)
        ):
            return None
        return "" if len(left) <= 18 else "，"
    if left.endswith(
        ("时", "下", "中", "后", "期间", "之后", "之上", "之后", "过程中")
    ) and left.startswith(
        (
            "当",
            "在",
            "参与",
            "完成",
            "获取",
            "进入",
            "活动",
            "使用",
            "通过",
            "若",
            "每次",
            "此次",
            "本次",
            "玩家",
            "该",
            "选择",
            "点击",
            "达到",
            "版本",
        )
    ):
        if re.search(ACTION + "|将|可|会", right):
            return "，"
    if left.endswith(
        (
            "了",
            "是",
            "以及",
            "一种",
            "作为",
            "可以",
            "参与",
            "完成",
            "获得",
            "领取",
            "搭配",
            "通过",
            "的",
            "在",
            "将",
            "从",
            "会",
            "一个",
            "给",
            "向",
            "为",
            "与",
            "或",
            "和",
            "有",
            "一名",
            "一套",
            "一位",
            "第一",
            "一次",
            "一场",
            "对",
            "于",
            "会",
            "来自",
            "可以获得",
            "提出",
            "包括",
            "进入",
            "使用",
            "角色",
            "一个",
            "可",
            "还有",
            "举办",
            "加入",
            "有着",
            "需要",
            "或者",
            "之后",
            "全新",
            "表示",
            "带来",
            "出现",
            "名为",
        )
    ) and not re.search("^(?:因此|这里|再次|大家|那么|这次)", right):
        return ""
    if (
        re.search("(?:潮汐|主线|异闻|危行)?任务.*第.{1,3}[章幕]$", left)
        and re.fullmatch("[一-龥·「」]{3,16}", right)
        and not re.search("^(?:将|也|是|在|我们|之后|这|那么|大家)", right)
    ):
        return ""
    if left.endswith(
        (
            "章",
            "幕",
            "活动",
            "唤取",
            "任务",
            "玩法",
            "共鸣者",
            "武器",
            "服饰",
            "饰品",
            "系统",
            "联动",
            "功能",
            "模式",
        )
    ) and right.startswith("「"):
        return ""
    if left.endswith(("者", "属性", "角色", "佩戴", "技能", "状态", "武器", "类型")) and re.search(
        "^(?:使用|能够|装备|可以|会|佩戴|可|擅长)", right
    ):
        return "，"
    if (
        left.startswith(("在", "通过", "活动", "使用", "当", "若", "完成", "参与", "登录", "参加"))
        and len(left) < 19
        and not complete(left)
        and re.search(ACTION, right)
    ):
        return "，"
    if re.search(
        "^(?:通过|还可|并可|从而|并且|并在|并为|拥有|并获得|一同|为其|则可|成为|并能|保持|进入|获得|可根据|同样|自由|持续|带来)",
        right,
    ) and not complete(left):
        return "，"
    if (
        not PRED.search(left)
        and re.search(
            r"的(?:活动|角色|武器|玩法|服饰|内容|画面|道具|装备|剧情|功能|武器|日期|周边|唤取)$|」$|版本$",
            left,
        )
        and re.search(ACTION + "|预计|将在|会在|可以|调整|开启", right)
    ):
        return ""
    return None


def extract(q, parts):
    topic = q["topic"]
    candidates = []
    if topic in EXCLUDE:
        return candidates
    for j in range(len(parts)):
        for n in range(1, 4):
            p = parts[j : j + n]
            if len(p) < n or p[-1]["end"] - p[0]["t"] > 14:
                break
            combined = p[0]["text"]
            ok = True
            for a, b in zip(p, p[1:]):
                if b["t"] - a["end"] > 2 or b["t"] <= a["t"]:
                    ok = False
                    break
                sep = join(combined, b["text"])
                if sep is None:
                    ok = False
                    break
                combined += sep + b["text"]
            if not ok:
                break
            w = re.sub(
                r"^(与此同时|在\d+\.\d+版本(?:中|更新后)?)(?=(?!中|更新后|期间|将|与|的|上|会)[一-龥])",
                r"\1，",
                combined,
            )
            if len(w) > 53:
                break
            if w.count("「") == 0 and w.count("」") == 0:
                for tag in sorted(
                    [
                        tag["name"]
                        for tag in q["facts"]
                        if len(tag["name"]) >= 3 and tag["name"] in w
                    ],
                    key=lambda x: -len(x),
                ):
                    if re.search(
                        "(?:活动|任务|挑战|武器|版本|服饰|玩法|第.{1,3}幕)"
                        + re.escape(tag)
                        + "|"
                        + re.escape(tag)
                        + "(?:留影|网页|将会|将于|活动|也将|即将)",
                        w,
                    ):
                        w = w.replace(tag, "「" + tag + "」", 1)
                        break
            if "■" in w or "] " in w:
                continue
            if len(w) < 9 or cjk(w) < 6 or FILL.search(w) or not complete(w):
                continue
            if (
                w.count("「") == w.count("」") + 1
                and "「" in p[0]["text"]
                and n > 1
                and "」" not in p[0]["text"]
                and p[0]["text"].split("「")[-1] in {z["name"] for z in q["facts"]}
            ):
                w = w.replace(p[0]["text"], p[0]["text"] + "」", 1)
            if w.count("「") == w.count("」") and "「「" in w:
                w = re.sub("「「([^「」]+)」([^「」]+)」", r"「\1\2」", w)
            if "」」" in w or "「「" in w:
                continue
            if w.count("「") != w.count("」") or len(bare(w)) < len(w) * 0.71:
                continue
            if re.search("^「[^」]+」$", w):
                continue
            cue = len(set(re.findall(CUES.get(topic, r"(?!)"), w)))
            act = len(set(re.findall(ACTION, w)))
            if not PRED.search(w):
                continue
            plain = QUOTES.sub("名", w)
            if not PRED.search(plain) or (PRED.search(plain).end() >= len(plain) and not act):
                continue
            if p[0]["p"] < 0.88:
                continue
            if (
                re.search(
                    "^(?:以及|或者|包括|希望|我[们的]|那些|像|已经|通过|使用|带有|这时|这一|然后|这[个些位]|关于|触发|可能|后续|接着|接下来|当然|拿到|其中|其实|还有|最后|之前|除了|所有|同时|比如|新的|目前|所以|没错|那|另外|让我们|与|好|如果|却|而|以下|并|只有|还将|就是|相应|它|她们|他们|这样的|不仅|下面|并且|此次|另外|至于|没有|便可|近期|那就|［|是的|随之|此外|在此)",
                    w,
                )
                and act == 0
            ):
                continue
            if n > 1 and not (act or cue):
                continue
            if n > 1 and re.search("^.+了(?:活动|完成|领取|本次|漂泊者|在此|进入)|[啊呀吗哦]，", w):
                continue
            if len(w) > 32 and n > 1 and act == 0:
                continue
            has_named = bool(QUOTES.search(w))
            overlap = max([float(bare(x["name"]) in bare(w)) for x in q["facts"]] + [0])
            structured = bool(
                re.search(
                    r"\d+月\d+日|[四五]星|[0-9]+(?:个|次|枚|日|点)|第.{1,3}[幕章]|联名|携手|联动|共鸣属性|[0-9]+%",
                    w,
                )
            )
            weak = WEAK_START.search(w) and not (
                n > 1 and w.startswith(("在", "通过")) or cue and act
            )
            length = bounded(cjk(w) / 17) * bounded((60 - len(w)) / 21)
            score = (
                0.14 * length
                + 0.14 * mean([z["p"] for z in p])
                + 0.10 * mean([min(1, z["n"] / 2) for z in p])
                + 0.13 * min(1.0, act)
                + 0.07 * has_named
                + 0.13 * structured
                + 0.12 * overlap
                + 0.14 * min(1.0, cue)
                + 0.045 * min(2, max(0, cue + act - 1))
                - 0.15 * bool(weak)
                - 0.037 * (n - 1)
            )
            if re.search("联名|合作|联动|携手", w) and topic == "联动周边":
                score += 0.12
            if re.search(
                "预计|后续|更多|信息|带来|的是|就是|这边|为了|一点|听到|看见|似乎|相信|各位|这也是|同步|也将|同样|不会|我们|他们|的朋友|这个|介绍|多少|希望|之前|各种|一样|感觉|她的|他的|它的",
                w,
            ):
                score -= 0.059
            if re.search(
                r"^(?:于|在|自)?\d+月|^将会|^还会|^将于|^即可|^即将|^进入|^可以|^有机会|^只[有需]|^并|^这就|^从|^为了|^通过|^是|^而|^接|^同时|^我们|^一个|^就|^会|^还有|^将|^对|^包含|^用于|^也|^已经|^另外|^此外",
                w,
            ):
                score -= 0.14
            if re.search(r"^(?:在|当|活动|更新|版本)|^第.{1,4}章", w) and re.search(
                r"(?:将于|上线|开启|活动期间|完成|版本更新后)", w
            ):
                score += 0.05
            if (
                topic in ("主线任务与新区域", "剧情与世界观")
                and n == 1
                and p[0]["n"] >= 2
                and re.search(
                    r"^(?:在.{2,8}(?:中|后)，)?漂泊者(?:还|也)?将(?:会|在)?(?:遇见|遇到|来到|前往|进入|深入|开启|见证|探索|解锁|与).{2,18}$",
                    w,
                )
                and not re.search("遇到的|遇见的|一起$|深入$|中$", w)
            ):
                score += 0.43
            if score < 0.285:
                continue
            candidates.append(
                dict(
                    t=p[0]["t"],
                    end=p[-1]["end"],
                    text=w,
                    base=shorten(score),
                    source=[k for s in p for k in s["keys"]],
                    cue=cue,
                    action=act,
                    match=overlap,
                )
            )
    return candidates


def key_sentences(pool):
    if not pool:
        return []
    X = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True).fit_transform(
        [bare(c["text"]) for c in pool]
    )
    A = (X @ X.T).toarray()
    t = np.array([c["t"] for c in pool])
    end = np.array([c["end"] for c in pool])
    A[(t[:, None] <= end[None, :]) & (t[None, :] <= end[:, None])] = 0
    A[A < 0.055] = 0
    A /= np.maximum(1e-8, A.sum(1, keepdims=True))
    r = np.ones(len(pool))
    prior = np.array([max(0.01, c["base"]) ** 2 for c in pool])
    prior /= prior.mean()
    for _ in range(14):
        r = 0.20 * prior + 0.80 * r @ A
    for c, val in zip(pool, r):
        c["score"] = shorten(0.88 * c["base"] + 0.12 * val / max(r))
    return pool


def publish(q, z):
    """Demand a finite announcement or a concrete feature with its object."""
    if z.get("profile") or z.get("linked"):
        return True
    w = z["text"]
    p = q["topic"]
    base = QUOTES.sub("名称", w)
    if (
        p in ("主线任务与新区域", "剧情与世界观")
        and re.search("^漂泊者(?:还|也)?将(?:会)?(?:深入|与.{1,7}并肩|解锁|遇见|遇到|体验到)", w)
        and coherent(w)
    ):
        return True
    if p == "新共鸣者与武器":
        return bool(
            re.search("五星.{1,17}(?:上线|开放|登场|实装|上架)|一[名位].{2,8}属性的[四五]星", base)
        )
    if not coherent(w):
        return False
    if (
        p == "服饰外观"
        and re.search(r"服饰|饰品|涂装", w)
        and re.search(
            r"上架商城|更新后上线|将在.{1,12}版本与.{1,6}见面|可(?:以|在).{1,12}(?:更换|领取|获取)",
            w,
        )
    ):
        return True
    if (
        p == "版本活动"
        and re.search(r"(?:活动|玩法|挑战|签到)", w)
        and re.search(r"更新后.{0,6}与.{1,7}见面|将开启|可连续挑战", w)
    ):
        return True
    if p == "唤取安排" and re.search(r"(?:将开放|将开启).{1,7}(?:角色|武器).{0,6}唤取", w):
        return True
    if p == "探索玩法与系统" and re.search(
        r"^漂泊者(?:还|也)?可以.{0,3}(?:调查「.+」|运用.{1,8}能力)$", w
    ):
        return True
    if (
        p == "联动周边"
        and re.search("(?:合作|推出).+(?:手办|套组|周边|雕像)$", w)
        and not re.search("推出的", w)
    ):
        return True
    if not coherent(w, True):
        return False
    # Strip nominal modifiers when checking for a main verb.
    if re.search(
        r"^(?:感受|体验|此外|以上|其次|首先|为了|想要|大致|均可|继续|跟随|最后|其中|并且|联动角色|参与活动|一起|全都|大家|比如|接着|就是|同时|也将|只要|就可以|在此|那么|自[0-9]|对了|值得|从而|获得的|你|看到|可以看到|准备|看过|本期|简单|答案)|(?:的基础上|的前提下|的内容|的功能|的活动唤取|更新后|的机会|的体验|的主题|的地方|具体时间|的方式|的玩法|详情|的优化|获得奖励|基础上|之前|的信息|等内容|福利|一起|劳动|准备就绪|的声|的奖励|的情况下|一样|的伙伴|的消息|的同时|的效果|的提升|的活动|一起探索|的一个|的联动|的按钮|的操作)$|通过.{0,6}进入|搞事情|回顾|至于|或许|听起来|随之|我们可以|留给|不知道|了(?:完成|进入|进行|活动|获得)|的声[已管]|在[0-9.]+版本上线的",
        w,
    ):
        return False
    if re.search(
        "的内容|优化基础|提供的|共同推出的|合作推出的|联动的|为主题的|(?:更新|开启|提供|上线|支持|活动)的.{2,16}$",
        base,
    ) and not re.search(
        r"(?:将于|将在|会在|将开放|可领取|将会|新增|支持.{3,}的|正式开放|将推出)", base
    ):
        return False
    if re.search(
        "^.{0,6}的(?:探索|冒险)|^在当前|^在.{1,12}原有|^当前|^自从|^有可能|^它|^她|^他|的伙伴|^导致|相关的内容|[^0-9]了活动|另外|感觉|周边信息|的景象|的细节|的准备|可通过.{1,16}兑换$|将使用.{1,12}材料$|^(?:通过|完成|进入|前往|选择|收集|在.{1,8}的基础).{1,18}奖励$|感兴趣",
        w,
    ):
        return False
    if p in ("主线任务与新区域", "剧情与世界观"):
        return bool(
            re.search(
                "(?:将于|正式|将会|即将|将同步|将开启|开放|将新增|加入|可获得|潮汐任务.{1,25}开启|出现了|将前往|会迎来|可解锁|新区域|将与.{1,8}一同|将遇到|将解锁)",
                base,
            )
            and re.search(
                "任务|版本|[0-9]月|第.{1,3}幕|区域|地图|新地区|共鸣者|探索|解锁|旅程|剧情|章节|乘客",
                w,
            )
        )
    if p == "探索玩法与系统":
        return bool(
            re.search(
                r"(?:可以|即可|可[以自通选择]|能够|将|支持|解锁|进入|升级|新增|获得|使用|激活)",
                base,
            )
            and re.search(
                "功能|升级|新增|模式|解锁|使用|可以.{1,18}(?:次|区域|功能|激活|挑战|方式|变化|曲目|道具|奖励|新玩法)|可获得|可在|将新增|通过.{2,18}(?:获得|进入|激活|开启|解锁|变化)",
                base,
            )
        )
    if p == "唤取安排":
        if (
            any(f["text"].endswith(" UP") for f in q["facts"])
            and "共鸣者" in base
            and not any(f["name"] in w for f in q["facts"])
        ):
            return False
        return bool(
            re.search("(?:唤取|保底)", w)
            and re.search("(?:将.{0,14}(?:开启|开放|上线)|共享|累计|可以选择|支持|可获得)", base)
        )
    if p == "联动周边":
        return bool(
            re.search("联名|联动|合作|携手|周边|特别活动", w)
            and re.search(
                "(?:将.{0,20}(?:上线|推出|开展|合作|发售|预售|联动|开启|开售|登场|上架)|携手.+推出|合作推出[^的]|联名.{0,9}发售|推出联动|正在筹备|官宣|开启.{2,10}合作)",
                base,
            )
        )
    if p == "系统优化":
        if re.search(
            "^优化前|对比$|调整前$|优化内容$|的背包$|等优化$|优化相关|优化项目$|本次更新后$|^相关|^至于|有所优化$|详情$|预览$",
            w,
        ):
            return False
        return bool(
            re.search("(?:支持|新增|提升|优化|升级|增加|调整|切换|上线|迭代|开放)", base)
            and (
                re.search(
                    "界面|系统|下载|功能|分辨率|新增|预设|支持|优化|设置|调整|升级|增加|切换|开放",
                    base,
                )
            )
            and not re.search(
                "^(?:开放|预告)[0-9]|完成了|基础上|的新变化|优化了$|相关介绍|优化的|新增。|新的优化|更新内容|的内容|优化后|提交|本次还会",
                w,
            )
        )
    if p == "服饰外观":
        return bool(
            re.search(
                "(?:上架|下架|新增|开放|领取|上线|可获得|见面|可解锁|可获取|赠送|推出|登场|售卖)",
                base,
            )
        )
    if p == "版本活动":
        return bool(
            re.search(
                "开启|登场|开放|上架|解锁|推出|可获得|可领取|免费领取|免费获得|上线|可参与|赠送|返场|参与即可|预售|将有|可获取|与.{2,9}见面",
                base,
            )
        )
    return False


def fit_line(q, z):
    w = z["text"]
    p = q["topic"]
    if z.get("profile"):
        return 1.5
    if not publish(q, z):
        return -1.0
    if z.get("linked"):
        return z["score"] + 0.08
    if not re.search(
        r"见面|调查|体验到|深入|将|可以|[可已]获|开启|开放|上架|获得|领取|新增|支持|提升|优化|即将|上线|调整|完成|起[到更]|能够|发布|携手|合作|推出|进入|可[以在获由从解领用通]|登场|[一名位]共鸣者|举行|解锁|增加|切换|上线|达成|遇到|遇见|指定|设有|配备|正在|出现在|选择|联动|成为|造成|解锁|推出|揭开|加入|升级|施放|释放|前往",
        w,
    ):
        return -1.0
    if p == "新共鸣者与武器" and not re.search(r"五星|共鸣者|武器|角色|上线|释放", w):
        return -1.0
    if p == "唤取安排" and not ("唤取" in w and re.search("开启|活动|开放|可以|上线", w)):
        return -1.0
    if p == "版本活动" and not re.search("活动|挑战|开启|获得|领取|上架|登场|推出|见面", w):
        return -1.0
    if p == "联动周边" and not re.search(
        r"联名|携手|联动|合作|推出|周边|预售|发售|开售|手办|限定", w
    ):
        return -1.0
    value = (
        z["score"]
        + 0.18 * bool(re.search(r"\d+月\d+日", w))
        + 0.08 * bool(re.search("上架商城|服饰.{1,12}见面|服饰.{1,12}上线", w))
        + 0.045 * ("「" in w)
        + 0.045 * z["match"]
        + 0.09 * bool(re.search(r"\d+月\d+日|[四五]星|第.{1,3}幕", w))
    )
    if not re.search(CUES.get(p, "(?!)"), w) and not re.search(
        "遇到|遇见|前往|见面|调查|推出|深入", w
    ):
        value -= 0.10
    if re.search(
        r"通过|当.+时|进行|依旧|达到|参与|期待|同步|进一步|后续|各种|留意|可能|一定|感到|我们|大家|为大家|此前|等等|还会|这次|全都|届时|有关|似乎|其他|各位|相应|陆续",
        w,
    ):
        value -= 0.045
    return value


def select(q, rows):
    out = []
    for s in sorted(
        rows, key=lambda r: (-int(publish(q, r)), -fit_line(q, r), -r["score"], r["t"])
    ):
        if s["score"] < (0.595 if out else 0.46):
            continue
        if out and not publish(q, s) and s["score"] < 0.69:
            continue
        if any(
            (x.get("profile") and "属性" in s["text"])
            or not (x["end"] + 2 < s["t"] or s["end"] + 2 < x["t"])
            or similar(s["text"], x["text"]) > 0.50
            for x in out
        ):
            continue
        out.append(s)
        if len(out) >= 1 + int(q["end"] - q["start"] >= 60):
            break
    return sorted(out, key=lambda r: r["t"])


def caption(q, lines):
    topic = q["topic"]
    if topic in EXCLUDE:
        return topic, 0.0, []
    options = []
    fw = []
    cited = defaultdict(list)
    for part in lines:
        for s in QUOTES.findall(part["text"]):
            s = phrase(s)
            if bad_name(s) or len(s) > 14:
                continue
            cited[s].append(part)
    for f in q["facts"]:
        w = f["name"]
        v = f["score"]
        if len(w) > 14 or bad_name(w):
            continue
        if w in cited:
            v += 0.12
        if any(bare(w) in bare(a["text"]) for a in q["sentences"]):
            v += 0.12
        if len(w) == 2 and not f["echo"] and topic != "新共鸣者与武器":
            v -= 0.2
        if topic == "唤取安排" and f["text"].endswith(" UP"):
            fw.append(f)
        if not f["fit"] and topic != "系统优化":
            v -= 0.13
        if f["type"] == "角色" and topic == "新共鸣者与武器" and f["echo"] and len(w) <= 6:
            v += 0.13
        options.append(dict(text=w, t=f["t"], sub=False, score=shorten(v)))
    for name, group in cited.items():
        count = sum(z["n"] for z in group)
        best = max(
            group, key=lambda z: (int(bool(re.search(CUES.get(topic, "(?!)"), z["text"]))), z["p"])
        )
        mentioned = any(bare(name) in bare(a["text"]) for a in q["sentences"])
        v = (
            0.31
            + 0.15 * bounded(count / 4)
            + 0.09 * best["p"]
            + 0.13 * mentioned
            + 0.11 * bool(re.search(CUES.get(topic, "(?!)"), best["text"]))
        )
        if (len(name) == 2 and count < 4) or len(name) > 11:
            v -= 0.15
        if topic in ("系统优化", "版本活动") and mentioned:
            v += 0.075
        options.append(dict(text=name, t=best["t"], score=shorten(v), sub=True))
    if fw:
        txt = "、".join(z["name"] for z in fw[:3])
        if len(txt) <= 13:
            options.append(dict(text=txt, t=fw[0]["t"], score=0.90, sub=False))
    options.sort(key=lambda z: (-z["score"], z["t"]))
    result = (topic, 0.0)
    if options and options[0]["score"] >= 0.59:
        result = (options[0]["text"], min(1, options[0]["score"]))
    return result[0], result[1], options


def document(v, Q, B, M):
    allrows, proof = review(v)
    gifts = read(cache / (v + "_gifts.json"))
    correction = read(cache / (v + "_reread.json"))
    name, head = episode_title(v, B, correction)
    titles = {bare(x["text"]) for x in head["screen"] if similar(x["text"], name) > 0.48}
    df = Counter()
    for q in Q:
        df.update(
            {
                phrase(b["w"])
                for bs in B[q["start"] : q["end"]]
                for b in bs
                if b["layout"] == "版面文字" and b["p"] > 0.80
            }
        )
    background = {
        w for w, n in df.items() if (n >= len(Q) * 0.32 and len(w) > 2) or bare(w) in titles
    }
    logs = {}
    for q in Q:
        stats = list(enumerate(B[q["start"] : q["end"]], q["start"]))
        ls = tracks(q, allrows)
        if q["topic"] == "兑换码":
            fs, ftrace = voucher(q, B, correction)
        else:
            fs, ftrace = tags(q, stats, ls, background)
        if q["topic"] == "兑换码":
            fs = reward_review(q, fs, gifts)
        else:
            fs = [f for f in fs if not exclude_tag(f, q["topic"])]
        if q["topic"] == "唤取安排":
            fs = banner_tags(q, stats, ls, fs, proof["declarations"])
        intro = named_intro(q, proof["declarations"])
        if intro:
            fs = [
                f
                for f in fs
                if f["name"] == intro["name"]
                or not (
                    f["name"] in intro["name"]
                    or f["type"] == intro["type"]
                    and similar(f["name"], intro["name"]) >= 0.55
                )
            ]
        if q["topic"] == "新共鸣者与武器":
            name_hist = Counter(
                x["w"]
                for _, bs in stats
                for x in bs
                if x["k"] == "角色" and x["layout"] == "版面文字" and 1 <= len(x["w"]) <= 7
            )
            near = [
                z
                for z in proof["declarations"]
                if z["type"] == "角色" and 0 <= z["t"] - q["start"] <= 300
            ]
            if near and not intro:
                z = min(near, key=lambda z: z["t"])
                key = z["name"]
                alias = [
                    w
                    for w, n in name_hist.items()
                    if n >= 0.46 * len(stats)
                    and (
                        w in key
                        and len(w) >= len(key) - 1
                        or len(w) >= 3
                        and similar(w, key) >= 0.66
                    )
                ]
                if alias:
                    intro = dict(
                        z,
                        t=next(
                            t
                            for t, bs in stats
                            if any(x["w"] in alias and x["k"] == "角色" for x in bs)
                        ),
                        context=True,
                    )
                    fs = [f for f in fs if f["name"] == key or f["name"] not in alias]
        q["facts"] = fs
        pool = key_sentences(
            [s for s in extract(q, ls) if coherent(s["text"])]
            + linked_sentences(q, ls)
            + (profiles(q, ls) if q["topic"] == "新共鸣者与武器" else [])
        )
        q["sentences"] = select(q, pool)
        title, rel, opts = caption(q, ls)
        if q["topic"] in ("主线任务与新区域", "探索玩法与系统") and title == q["topic"] and fs:
            primary = next(
                (
                    f
                    for f in fs
                    if f["fit"]
                    and f["support"] >= max(12, 0.32 * len(stats))
                    and 3 <= len(f["name"]) <= 10
                ),
                None,
            )
            if primary:
                title = primary["name"]
                rel = 0.75
        if q["topic"] == "唤取安排" and any(z["text"].endswith(" UP") for z in fs):
            names = []
            for z in fs:
                if z["text"].endswith(" UP") and len("、".join(names + [z["name"]])) <= 13:
                    names.append(z["name"])
            title = "、".join(names)
            rel = 0.94
        if intro:
            opts.insert(0, dict(t=intro["t"], text=intro["name"], score=1.5, sub=True))
            title = intro["name"]
            rel = 1.0
            if not intro.get("context"):
                q["declared"] = intro["type"]
            else:
                q["context_role"] = intro["name"]
        if (
            title != q["topic"]
            and not intro
            and (
                re.search(
                    r"[\[\]■。]|^.{1}的|全新常驻|新增$|活动内$|^.{1,6}新增|^.{1,5}迭代：|^下载$|^功能优化|^全新|^主题场景|^游戏$|介绍$|^第.次|^先行|^在|^部分|^开放|^全部|^以上|^更多|体验$",
                    title,
                )
                or rel < 0.63
            )
        ):
            title = q["topic"]
            rel = 0
        q.update(title=title, name_score=rel)
        if q["topic"] == "唤取安排" and fs:
            q["sentences"] = [
                c
                for c in q["sentences"]
                if re.search("活动唤取|保底|开启|开放|返场", c["text"])
                and not re.search("从中|进行唤取$|^活动.*中$", c["text"])
            ]
        if q["topic"] == "新共鸣者与武器":
            q["sentences"] = [
                c
                for c in q["sentences"]
                if c.get("profile") or c["score"] >= 0.65 and re.search(CUES[q["topic"]], c["text"])
            ]
        logs[q["id"]] = {"title_options": opts, "sentences": pool, "fact_ranking": ftrace}
    return name, dict(header=head, chapters=logs, profile_check=proof)


def go(v):
    Q, B, M, _ = source(v)
    name, log = document(v, Q, B, M)
    save(cache / (v + "_text.json"), dict(name=name, Q=Q))
    save(cache / (v + "_stories.json"), log)
    return (
        v,
        name,
        len([q for q in Q if q["title"] != q["topic"]]),
        sum(len(q["sentences"]) for q in Q),
        sum(len(q["facts"]) for q in Q),
    )


if __name__ == "__main__":
    print(parallel(go, n=5))
