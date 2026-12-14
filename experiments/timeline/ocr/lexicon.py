"""General typography and broadcast vocabulary. No entity dictionaries or reference transcriptions."""

import re
import unicodedata
from functools import lru_cache
import numpy as np
from cues import get_links, cue

PATTERNS = [
    r"共鸣者|角色|共鸣能力|角色突破|技能升级|技能介绍|共鸣属性|声优|配音|CV[:：]?|共鸣技能|共鸣解放|共鸣回路|常态攻击|延奏技能|变奏技能",
    r"武器|武装|长刃|臂铠|迅刀|佩枪|音感仪|专武",
    r"活动|挑战|任务|庆典|节庆|联赛|[大竞]赛|派对|登录|签到|福利|常驻|限时|第[一二三四五六七八九\d]+[章幕]|前往参与",
    r"唤取|卡池|获取概率|UP[!！]?$|概率提升|[上下一二]半|第[一二]期|复刻|限定五星",
    r"20\d\d.{0,4}\d|[0-9]{1,2}月.{0,2}日|有效[期时]|截止|即日起|UTC|\d{1,2}[/.-]\d{1,2}[/.-]\d",
    r"兑换码|礼包码|口令|兑换方式|兑换时间|^[A-Z0-9]{6,22}$",
    r"奖励|领取|星声|贝币|礼包|赠送|免费|调谐器|物资|结晶|密音|波纹|补给|礼包|[X×＊*]\s*\d|资源箱|唤声|兑换奖励",
    r"^[×*X]?\s*\d{1,6}\s*[×*X]?$",
    r"探索|系统|功能|玩法|机制|战斗|道具|工具|装置|模式|交互|声骸|养成|装备|敌人|技能|操作|界面|关卡|攻击|战技|地图功能|副本|试炼|经验",
    r"全新|新增|情报|登场|即将|首次|解锁|预告|介绍|[一二三四五]星|展示",
    r"RIGHTS|KURO|GAMES|版权所有|最终|实[际院]|仅供|为准|素材内容|^鸣潮$|开发中|免责声明|画面仅|请以|具体|参考|演示效果|使用条款|版权所有|RESERVED",
    r"版本|前瞻|特别节目|新版本|^\d\.\d$",
    r"道具|涂装|称号|名片|皮肤|头像|印章|自选|纪念品|奖励一览",
    r"联动|联合|周边|主题店|礼盒|联名|发售|手办|预售|线下|门店|电影|限量|快闪|主题曲|合作|套餐|制作中|比例模型|会场|合作伙伴|音乐会|立牌|毛绒|展会|音乐专辑|典藏",
    r"优化|体验提升|改进|调整|便捷|便利|一键|简化|批量|上限|修复|设置|支持|适配|效率|性能|管理|快速",
    r"地区|区域|地图|场景|地形|国度|大世界|地貌|地表|城镇|地点|地标|地界|地面|深处|遗迹|[湾原岛港山镇谷城岭村宫园]$",
    r"服饰|时装|上架|服装|装扮|折扣|外观|衣装|换装|商城|皮肤|穿搭|装束",
    r"公告|维护|更新|时间|将在|开启|上线|结束|开放|时间为",
    r"下面|接下来|然后|首先|最后|欢迎|再来看|除此|此外|以上就是|接着|再来|说到|还有|下一个|一起看看|为大家|下面就",
    r"谢谢|感谢|再见|下期|拜拜|下次见|告别|敬请期待|本期|结束语|到这里|观看",
    r"漂泊者|大家好|主持|欢迎来到|前瞻特别节目|各位好|制作人|策划|本次节目",
    r"主线|主章|剧情|故事|世界观|潮汐任务|篇章|新章|降临|危行|角色伴星|伴星任务|预告片|PV|短片|主题曲|动画|特别影像",
    r"倒计时|即将开始|稍后|直播间|正在加载|请稍[候等]|准备中|^\d{1,2}:\d\d$",
    r"^\d{1,2}[:：.]\d\d$|\d+级|^\d{1,2}/\d+$|解锁条件|注意事项",
    r"我[们的]|[你他她]们|啊|呢|呀|哇|哦|那么|可以|玩家|各位|其实|就是|所以|感觉|一个|会有|这样|没有|这个|的话|非常|也会|这次",
    r"第.{1,3}[章幕]|[「『《]|[」』》]|·",
    r"系统|玩法|机制|模式|工具|道具|能力",
    r"^全新|^新增|^新[增一]|^限时|^活动|^版本",
    r"周年|生日|纪念|感谢|感恩|特别|欢庆",
    r"武器活动|角色活动|武器.*取|角色.*取|限定唤取|活动唤|UP[!！]?$",
    r"^([a-z0-9 ]{1,6})?鸣潮|WUTHERING|KUR[O0]|R[1I]GHT|RESERV",
    r"展[示现]|最终|仅供|实际|请以|说[明眀]|具体",
    r"[X×*]\s*\d+\s*$",
    r"持续|相遇|闪避|受到|伤害|效果|属性|增加|提升|敌人|造成|释放|等级|状态|秒|强度",
    r"典藏|联动|联名|合作|周边|比例|售卖|官方|旗舰店|开放预约",
]
# Category descriptors only. Avoid any geographic names.
RGX = [re.compile(p, re.I) for p in PATTERNS]
K = len(RGX)
NORMAL = re.compile(r"[^0-9A-Z一-鿿]")


@lru_cache(maxsize=250000)
def norm(text):
    return NORMAL.sub("", unicodedata.normalize("NFKC", text).upper())


@lru_cache(maxsize=250000)
def keywords(text):
    t = unicodedata.normalize("NFKC", text).upper().replace(" ", "")
    return np.fromiter((bool(p.search(t)) for p in RGX), dtype=np.float32, count=K)


def pattern(text):
    t = unicodedata.normalize("NFKC", text)
    word = norm(text)
    n = max(len(word), 1)
    L = max(1, len(t))
    a = sum(s.isupper() for s in t)
    d = sum(s.isdigit() for s in word)
    z = sum("一" <= s <= "鿿" for s in word)
    return [
        np.log1p(n),
        a / L,
        z / n,
        d / n,
        len(set(word)) / n,
        len(word) / L,
        n <= 2,
        3 <= n <= 5,
        6 <= n <= 9,
        n >= 12,
        n >= 18,
        2 <= z <= 8,
        a >= 6,
        z == 0,
        d == 0,
        z == n,
        t.count(" ") / L,
        any(k in t for k in ":/-"),
        any(k in t for k in "·,、。!《「」"),
        t[0:1].isdigit(),
        t[-1:].isdigit(),
        word.endswith("UP"),
        "鸣潮" in word,
        word == "鸣潮",
        bool(re.search("[*×X]\\d+", t)),
        bool(re.fullmatch(r"[A-Z0-9]{6,21}", t)),
        bool(cue(word)),
        *keywords(t),
    ]
