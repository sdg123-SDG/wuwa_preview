"""Evaluate the actual display policy at equal budget using random paired chapter samples.
No judgments are supplied or inferred. Evaluators can see the unequal assignment within a panel.
"""

from base3 import *
import argparse, subprocess, shutil, re

OUT = ROOT / "review_pairs"
CHOICES = ("甲更好", "乙更好", "相当", "都不合适", "无法判断")


def assemble():
    rng = np.random.default_rng(SEED + 26)
    sample = []
    for v in VERS:
        q = read(ROOT / f"enhanced/v{v}/chapters.json")
        a, b = [[x for x in q if x["count"] == k] for k in (1, 3)]
        assert len(a) == len(b) >= 2
        ai, bi = rng.choice(len(a), 2, replace=False), rng.choice(len(b), 2, replace=False)
        for i, j in zip(ai, bi):
            sample.append((v, sorted([a[i], b[j]], key=lambda x: x["index"])))
    rng.shuffle(sample)
    order = np.array([False, True] * 9)
    rng.shuffle(order)
    public = []
    hidden = []
    blank = []
    seen = set()
    for k, ((v, chapters), left) in enumerate(zip(sample, order), 1):
        question = f"D{k:02d}"
        blank.append(dict(id=question, preference="", note=""))

        def panel(dynamic):
            ans = []
            for c in chapters:
                n = c["count"] if dynamic else 2
                imgs = [
                    dict(clock=a["clock"], original="../../../" + a["file"], frame=a["frame"])
                    for a in c["images"][:n]
                ]
                assert all((OUT / p["original"]).resolve().is_file() for p in imgs)
                seen.update(x["frame"] for x in imgs)
                ans.append(dict(topic=c["topic"], time=c["time"], images=imgs))
            assert sum(len(a["images"]) for a in ans) == 4
            return ans

        public.append(dict(id=question, v=v, panels=[panel(left), panel(not left)]))
        hidden.append(
            dict(
                id=question,
                v=v,
                adaptive="甲" if left else "乙",
                chapter_a=chapters[0]["index"],
                chapter_b=chapters[1]["index"],
            )
        )
    assert len(seen) == 90
    return public, hidden, blank


def build():
    OUT.mkdir(exist_ok=True)
    pub, secret, rows = assemble()
    check = OUT / "blank.csv"
    if check.exists() and readcsv(check) != rows:
        raise RuntimeError("Protected review file")
    write_csv(check, rows)
    dump(OUT / "prompts.json", pub, True)
    write_csv(OUT / "audit_only/key.csv", secret)
    spec = dict(
        questions=len(pub),
        episodes=Counter(x["v"] for x in pub),
        distinct_images=90,
        reviewers=0,
        random_state=SEED + 26,
    )
    dump(OUT / "plan.json", spec, True)
    template = (ROOT / "viewer.shell").read_text()
    css = template.split("<style>")[1].split("</style>")[0]
    doc = """<!doctype html><html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>速览方案对照</title>
<style>__CSS__
main{max-width:1550px}section article{padding:14px}h3{font-size:15px;margin:0 0 8px}h2{margin:5px 0 15px}
#panels{display:grid;gap:18px;grid-template-columns:repeat(2,minmax(0,1fr))}.set{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:7px;margin:12px 0 21px}
.panel{margin:0}.status{padding:16px 0}nav{position:sticky;bottom:0;background:var(--bg);border-top:1px solid var(--b)}
@media(max-width:800px){#panels{grid-template-columns:1fr}}
</style></head><body><header><div><mark>实验三　同等展示量</mark><h1>哪组图更适合快速浏览？</h1>
<p>每题给出同一期的两个预测章节。两种方案各用四张图。请判断哪一组更能体现两个章节的重要信息，同时减少相似画面。主题和时间为机器预测，点击可查看原图。再点一次可取消选择，关闭前请另存作答。</p></div></header>
<main><div class="row space"><h2 id="where"></h2><button id="answers">查看评分 CSV</button></div>
<div id="panels"></div><nav id="actions" class="row"></nav>
<dialog id="zoom"><button onclick="this.parentNode.close()">关闭</button><img id="pic" alt="原始帧"></dialog>
<dialog id="results"><button onclick="this.parentNode.close()">关闭</button><p>请全选并复制下方 CSV，在项目服务器另存 UTF-8 文件。当前页不自动保存。</p><textarea id="data" readonly></textarea></dialog>
</main><script type="application/json" id="questions">__DATA__</script><script>
'use strict';
const el=id=>document.getElementById(id),questions=JSON.parse(el('questions').textContent),votes=new Map();
const mk=(tag,txt='',cls='')=>{const n=document.createElement(tag);n.textContent=txt;n.className=cls;return n};
const button=(text,action,cls='')=>{let a=mk('button',text,cls);a.onclick=action;return a};
let i=0;
function show(){
 let q=questions[i],a=el('actions'),b=el('panels');a.replaceChildren();b.replaceChildren();
 el('where').textContent=q.id+'　·　'+q.v+'　·　已评 '+votes.size+' / '+questions.length;
 q.panels.forEach((panel,j)=>{
   let block=mk('article','','panel');block.append(mk('h2',j?'乙':'甲'));
   for(let r of panel){block.append(mk('h3',r.topic+'　'+r.time));const cards=mk('div','','set');
    for(let t of r.images){
     const f=mk('figure'),img=mk('img');img.src=t.original;img.alt=r.topic+' '+t.clock;
     let btn=button('',()=>{el('pic').src=t.original;el('zoom').showModal()},'img');
     btn.append(img);f.append(btn,mk('small',t.clock));cards.append(f)
    }block.append(cards)
   }b.append(block)
 });
 const change=k=>{i+=k;show();window.scrollTo(0,0)};
 const prev=button('上一题',()=>change(-1));prev.disabled=i===0;a.append(prev);
 for(const choice of __OPTIONS__){
  let btn=button(choice,()=>{if(votes.get(q.id)===choice)votes.delete(q.id);else votes.set(q.id,choice);show()},votes.get(q.id)===choice?'current':'');
  btn.setAttribute('aria-pressed',votes.get(q.id)===choice);a.append(btn)
 }
 const next=button('下一题',()=>change(1));next.disabled=i===questions.length-1;a.append(next)
}
el('answers').onclick=()=>{el('data').value=['id,preference,note',...questions.map(q=>q.id+','+(votes.get(q.id)||'')+',')].join('\\n');el('results').showModal();el('data').select()};
window.addEventListener('beforeunload',event=>{if(votes.size){event.preventDefault();event.returnValue=true}});
show();
</script></body></html>"""
    data = json.dumps(pub, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e")
    doc = (
        doc.replace("__CSS__", css)
        .replace("__OPTIONS__", json.dumps(CHOICES, ensure_ascii=False))
        .replace("__DATA__", data)
    )
    runtime = doc.split("<script>")[-1].split("</script>")[0]
    if shutil.which("node"):
        from viewer3 import JS_SMOKE

        test = """assert.equal(el('panels').children.length,2);el('actions').children[1].onclick();assert.equal(votes.size,1);
        el('actions').children[6].onclick();assert.equal(i,1);el('answers').onclick();assert(el('data').value.includes('D01,甲更好,'));
        assert.equal(el('data').value.split('\\n').length,19);"""
        subprocess.run(["node", "--check"], input=runtime, text=True, check=True)
        subprocess.run(
            ["node", "-e", JS_SMOKE.replace("dataset", "questions") + runtime + test],
            input=data,
            text=True,
            check=True,
        )
    (OUT / "index.html").write_text(doc, encoding="utf-8")
    print("paired-display review", spec)


def assess(file):
    r = readcsv(Path(file))
    mapping = readcsv(OUT / "audit_only/key.csv")
    idx = {x["id"]: x["preference"] for x in r}
    assert len(idx) == len(r) == len(mapping) and set(idx) == {x["id"] for x in mapping}
    tally = Counter()
    group = defaultdict(Counter)
    for item in mapping:
        v = idx[item["id"]]
        assert v in CHOICES + ("",)
        key = (
            "空白"
            if not v
            else ("按需" if v[0] == item["adaptive"] else "固定")
            if v in CHOICES[:2]
            else v
        )
        tally[key] += 1
        group[item["v"]][key] += 1
    print(json.dumps(dict(total=tally, by_video=group), ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assess")
    a = p.parse_args()
    if a.assess:
        assess(a.assess)
    else:
        build()
