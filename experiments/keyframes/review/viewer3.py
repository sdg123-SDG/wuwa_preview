"""Build read-only offline gallery pages alongside the server data. No connection or remote assets needed."""

from base3 import *
import html, subprocess, shutil, re

JS_SMOKE = """
const assert=require('assert').strict;
class Elem{
 constructor(tag){this.tagName=tag.toUpperCase();this.children=[];this.open=false;this.value='';this.textContent='';this.classList={toggle(){}}}
 append(...children){this.children.push(...children)}
 replaceChildren(){this.children=[]}
 setAttribute(key,value){this[key]=value}
 select(){}
 showModal(){this.open=true}
 close(){this.open=false}
}
const elems={};
const document={getElementById(id){return elems[id] ||= new Elem('div')},createElement(tag){return new Elem(tag)}};
const window={addEventListener(){},scrollTo(){}};
document.getElementById("dataset").textContent=require('fs').readFileSync(0,'utf-8');
"""
JS_TEST = """
assert.equal(el('content').children.length,n);
const cardCount=()=>el('content').children.reduce((s,a)=>s+a.children[1].children.length,0);
const firstPic=()=>el('content').children[0].children[1].children[0];
firstPic().children[0].onclick();assert(el('original').src.startsWith('../../../data/frames/'));
assert(el('zoom').open);el('zoom').close();
el('pager').children[2].onclick();assert.equal(page,1);el('pager').children[0].onclick();assert.equal(page,0);
ver.value='3.7';ver.onchange();assert.equal(database.filter(visible).every(r=>r.v==='3.7'),true);
cat.value='missing';cat.onchange();assert(el('content').children[0].textContent.includes('没有'));
cat.value='';ver.value='';refresh();
if(blind){
 assert.equal(cardCount(),database[0].images.length);
 const vote=()=>firstPic().children[1].children[1].children[0].onclick();
 vote();assert.equal(votes.size,1);reply.onclick();assert.equal(el('answer').value.split('\n').length,total+1);
 assert(el('answer').value.includes(',合适,'));vote();assert.equal(votes.size,0);
}else{
 assert.equal(cardCount(),database.slice(0,n).reduce((s,r)=>s+r.count,0));
 more.onclick();assert.equal(cardCount(),3*n);q.value=database[0].images[0].clock;q.oninput();assert(visible(database[0]));
 q.value='';mode.value='展示三张';mode.onchange();assert(database.filter(visible).every(r=>r.count===3));
}
""".replace("split('\n')", "split('\\n')")


def make(blind, gallery="release"):
    base = ROOT / ("review" if blind else gallery)
    if blind:
        rows = [
            dict(r, time=showtime(r["start"]) + "–" + showtime(r["end"]))
            for r in read(base / "prompts.json")
        ]
        title = "章节配图盲评"
        note = "请独立判断每张图能否清楚地代表该章。允许多张合适，也可以全部不合适。来源、排序和先前选图均已隐藏。再次点选可取消，离开前请查看评分 CSV 并另存。"
    else:
        rows = []
        for v in VERS:
            for r in read(base / f"v{v}/chapters.json"):
                for a in r["images"]:
                    a["screen_information"] = [
                        dict(category=b["category"], text=b["text"])
                        for b in a["screen_information"]
                    ]
                rows.append(dict(r, v=v))
        title = {
            "release": "九期前瞻 · 精简模型",
            "consensus": "九期前瞻 · 五组模型联合选图",
            "enhanced": "九期前瞻 · 章节速览（探索版）",
            "ordered": "九期前瞻 · 章节速览（首图优化）",
        }[gallery]
        note = "按实验二预测的章节顺序浏览。每章选一至三张，平均两张。建议复核的章节仍保留全部图片。展开备选能查看每章前三张，搜索也包含备选图上的文字。"
        if gallery == "ordered":
            note = "按实验二的主题和章节浏览。依据两轮模型的得分重新排列速览，保持每章原有选图不变。展开后可查看备选，搜索也包括备选上的文字。复核标记只作提醒。"
    paths = set()
    for r in rows:
        for a in r["images"]:
            p = (base / (a["relative"] if blind else "../../../" + a["file"])).resolve()
            assert p == DATA / f"frames/{r['v']}/t_{a['second']:06d}.jpg" and p.is_file()
            assert p not in paths
            paths.add(p)
            if blind:
                assert set(a) == {"id", "when", "frame", "relative", "second"}
    encoded = (
        json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    assert json.loads(encoded) == rows
    page = (
        (ROOT / "viewer.shell")
        .read_text()
        .replace("__TITLE__", html.escape(title))
        .replace("__INTRO__", html.escape(note))
        .replace("__BLIND__", str(blind).lower())
        .replace("__JSON__", encoded)
    )
    js = page.split("<script>")[-1].split("</script>")[0]
    node = shutil.which("node")
    if node:
        subprocess.run([node, "--check"], input=js, text=True, check=True)
        subprocess.run([node, "-e", JS_SMOKE + js + JS_TEST], input=encoded, text=True, check=True)
    out = base / "index.html"
    tmp = out.with_suffix(".html.tmp")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(out)
    result = dict(
        episodes=len(set(r["v"] for r in rows)),
        chapters=len(rows),
        images=len(paths),
        sha256=sha(out),
        javascript_smoke=bool(node),
    )
    print(base.name, result)
    dump(ROOT / f"verification/viewer_{base.name}.json", result, True)


if __name__ == "__main__":
    make(True)
    if "--blind-only" not in sys.argv:
        make(False)
