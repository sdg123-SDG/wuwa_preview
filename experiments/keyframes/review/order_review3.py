"""Blind comparison for the complete disagreement set. No prefilled answers or historical selections in the interface."""

from base3 import *
from pairs_view3 import CHOICES
from viewer3 import JS_SMOKE
import argparse, subprocess, shutil, re

OUT = ROOT / "review_first"


def prepare():
    rng = np.random.default_rng(SEED + 641)
    items = []
    for v in VERS:
        old = read(ROOT / f"enhanced/v{v}/chapters.json")
        new = read(ROOT / f"ordered/v{v}/chapters.json")
        for a, b in zip(old, new, strict=True):
            assert (a["topic"], a["time"], a["index"]) == (b["topic"], b["time"], b["index"])
            assert sorted(a["seconds"]) == sorted(b["seconds"])
            if a["seconds"][0] != b["seconds"][0]:
                items.append((v, a, b))
    assert len(items) == 38
    rng.shuffle(items)
    order = np.repeat([0, 1], len(items) // 2)
    rng.shuffle(order)
    pub = []
    key = []
    rows = []

    def panel(r):
        p = r["images"][0]
        assert p["second"] == r["seconds"][0]
        img = dict(clock=p["clock"], original="../../../" + p["file"], frame=p["frame"])
        assert (OUT / img["original"]).resolve().is_file()
        return [dict(topic=r["topic"], time=r["time"], images=[img])]

    for j, ((v, a, b), side) in enumerate(zip(items, order, strict=True)):
        name = f"H{j + 1:02d}"
        both = [panel(a), panel(b)]
        if side == 0:
            both.reverse()
        pub.append(dict(id=name, v=v, panels=both))
        rows.append(dict(id=name, preference="", note=""))
        key.append(dict(id=name, v=v, chapter=a["index"], ordered="甲乙"[side]))
    assert Counter(a["ordered"] for a in key) == Counter(甲=19, 乙=19)
    seen = {r[0]["images"][0]["frame"] for item in pub for r in item["panels"]}
    assert len(seen) == 76
    return pub, key, rows


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    pub, key, rows = prepare()
    template = ROOT / "review_pairs/index.html"
    s = template.read_text()
    start = s.index('id="questions">') + len('id="questions">')
    end = s.index("</script>", start)
    data = json.dumps(pub, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    s = s[:start] + data + s[end:]
    s = (
        s.replace("速览方案对照", "章节首图对照")
        .replace("同等展示量", "单章首图")
        .replace("哪组图更适合快速浏览？", "哪张图适合放在章首？")
    )
    s = re.sub(
        r"<header>.*?</header>",
        lambda _: (
            """<header><div><mark>实验三　单章首图</mark><h1>哪张图适合放在章首？</h1>
<p>甲乙两张图来自同一章节。请选择更能概括该章、画面清楚的一张。若都可以或都不合适，请选择相应选项。单凭预测主题和图片不能判断时，可选无法判断。点击图片可查看原图。再次点击同一答案可取消，离开前请另存作答。</p></div></header>"""
        ),
        s,
        count=1,
        flags=re.S,
    )
    s = s.replace(
        "</style>",
        ".set{grid-template-columns:minmax(0,1fr)}.set img{width:100%;height:auto}</style>",
    )
    assert "D01" not in s and "原首图" not in s and "audit_only" not in s
    js = s.split("<script>")[-1].split("</script>")[0]
    test = r"""assert.equal(el('panels').children.length,2);assert.equal(questions.length,38);
for(let q of questions){assert(q.panels.every(p=>p.length===1 && p[0].images.length===1))}
el('actions').children[1].onclick();assert.equal(votes.size,1);
el('actions').children[6].onclick();assert.equal(i,1);el('answers').onclick();assert(el('data').value.includes('H01,甲更好,'));
assert.equal(el('data').value.split('\n').length,39);el('actions').children[0].onclick();el('actions').children[1].onclick();assert.equal(votes.size,0);"""
    node = shutil.which("node")
    assert node
    subprocess.run([node, "--check"], input=js, text=True, check=True)
    subprocess.run(
        [node, "-e", JS_SMOKE.replace("dataset", "questions") + js + test],
        input=data,
        text=True,
        check=True,
    )
    for path, values in [(OUT / "blank.csv", rows), (OUT / "audit_only/key.csv", key)]:
        if path.exists():
            assert readcsv(path) == [{k: str(v) for k, v in a.items()} for a in values], (
                "Review file edited, preserve it"
            )
        else:
            write_csv(path, values)
    dump(OUT / "prompts.json", pub, True)
    (OUT / "index.html").write_text(s, encoding="utf-8")
    print("38 blind comparisons, 76 images")


def assess(file):
    r = readcsv(Path(file))
    key = readcsv(OUT / "audit_only/key.csv")
    idx = {x["id"]: x["preference"].strip() for x in r}
    assert len(idx) == len(r) == len(key) == 38 and set(idx) == {x["id"] for x in key}
    tally = Counter()
    group = defaultdict(Counter)
    for item in key:
        s = idx[item["id"]]
        assert s in CHOICES + ("",)
        k = (
            "空白"
            if not s
            else ("调序后" if s[0] == item["ordered"] else "调序前")
            if s in CHOICES[:2]
            else s
        )
        tally[k] += 1
        group[item["v"]][k] += 1
    print(json.dumps(dict(total=tally, by_video=group), ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assess")
    a = p.parse_args()
    if a.assess:
        assess(a.assess)
    else:
        build()
