"""Offline data exploration for the recorded budget frontier, no backend, requests, or external assets."""

from reportbase3 import *
import shutil


def dataset():
    details = readcsv(ROOT / "tables/quality_curve/per_episode.csv")
    display = readcsv(ROOT / "verification/audit_display.csv")
    rank = readcsv(ROOT / "verification/order_metrics.csv")
    history = readcsv(ROOT / "tables/analysis/reference.csv")
    losses = readcsv(ROOT / "tables/analysis/cases.csv")
    time = readcsv(ROOT / "tables/chron_stress/folds.csv")
    wanted = ["average", "n_labels", "proposed", "recovered", "similar", "typed", "chapters", "n3"]
    inputs = []
    for v in VERS:
        pairs = [
            [
                {k: float(x[k]) for k in wanted}
                for u in ("base", "quality_text")
                for x in [one(details, v=v, method=u, average=str(s / 4))]
            ]
            for s in range(4, 13)
        ]
        first = one(display, v=v, mode="two")
        improved = one(rank, v=v, mode="brief")
        hand = [float(one(history, v=v, model=k)["n3"]) for k in ["old", "average"]]
        hit = [
            int(one(display, v=v, mode=k)["found"]) for k in ["two", "brief", "enhanced", "three"]
        ]
        c = Counter(a["reason"] for a in losses if a["v"] == v)
        counts = [c[k] for k in ["hit", "miss", "outside", "unmatched"]]
        assert (
            sum(counts) == int(first["ranked"])
            and hit[2] == int(improved["found"]) == pairs[4][1]["recovered"]
        )
        t = (
            []
            if v not in VERS[4:]
            else [
                int(one(time, v=v, name="ensemble_both_" + k)["recovered"])
                for k in ("two", "brief")
            ]
        )
        inputs.append(
            dict(
                v=v,
                curve=pairs,
                hit=hit,
                counts=counts,
                human=hand,
                ordered=float(improved["n3"]),
                p1=float(improved["p1"]),
                keys=int(first["available"]),
                rolling=t,
            )
        )
    assert sum(r["curve"][4][1]["recovered"] for r in inputs) == 363
    return inputs


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>选图实验 · 张数与覆盖</title>
<style>
:root{--paper:#f6f5ef;--fg:#183837;--light:#526864;--sea:#007d72;--line:#d5ded8;--sky:#526b83;--ochre:#9c571a;--red:#a44337}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--fg);font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1110px;margin:0 auto;padding:36px 26px 60px}h1{font-size:clamp(28px,4vw,46px);line-height:1.3;margin:18px 0 8px;letter-spacing:-.03em}
h2{font-size:20px;margin:0 0 12px}p{margin:6px 0 12px}header,.head,.flex,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{font-size:13px;letter-spacing:.13em;border-bottom:1px solid var(--fg);padding-bottom:14px}
a{color:var(--sea);font-weight:650;letter-spacing:0;text-underline-offset:4px}
.note,.hint{color:var(--light);font-size:14px}.hint{font-size:13px}
button,select{font:inherit;color:var(--fg);background:white;padding:7px 11px;border:1px solid #abc2ba;border-radius:6px;cursor:pointer}
button:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #b57628;outline-offset:3px}
.pane{background:#fff;border:1px solid var(--line);padding:24px;border-radius:14px;margin-top:20px}
.deck{display:grid;grid-template-columns:1.32fr 1fr;gap:18px}
.deck .pane{min-width:0}.value{font-size:30px;line-height:1.3;font-weight:670;display:block;margin:3px 0}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:13px;margin-top:22px}
.stats>div{border-top:2px solid var(--line);padding-top:9px}.stats>div:nth-child(2){border-color:var(--sea);color:var(--sea)}
input{width:100%;accent-color:var(--sea)}.plot{width:100%;height:auto;display:block;margin:12px auto 0}
.bar{width:100%;display:flex;gap:2px;border-radius:4px;overflow:hidden;height:24px;margin:16px 0}
.legend{justify-content:flex-start;font-size:13px;gap:16px}
[data-c]{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:6px}
.k{display:flex;gap:8px;justify-content:space-between;border-bottom:1px solid var(--line);padding:9px 0}
.k strong{font-size:18px}.hl{color:var(--sea)}.minus{color:var(--red)}
table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}td,th{padding:8px;text-align:right;border-bottom:1px solid var(--line)}
th{font-size:13px;color:var(--light);font-weight:600}td:first-child,th:first-child{text-align:left}td button{border:0;background:none;text-decoration:underline;padding:1px 6px;color:var(--sea)}
tr.on{background:#e8f4f0}footer{margin-top:20px}.wide{overflow-x:auto}.axis{color:var(--light);font-size:12px}
@media(max-width:770px){main{padding:20px 14px}.deck{display:block}.pane{padding:17px}.stats{grid-template-columns:1fr 1fr}.value{font-size:26px}header{font-size:12px}}
@media print{main{padding:0}.pane{break-inside:avoid}button,select,input{display:none}*{print-color-adjust:exact}}
</style><body><main>
<header><b>鸣潮前瞻　/　实验三</b><a href="../ordered/index.html">浏览章节与原图 ↗</a></header>
<div class="head"><h1>每章留几张图最合适？</h1><label>范围　<select id="episode" aria-label="选择期号"></select></label></div>
<p class="note">在已经生成的 507 个自动章节上改变总张数，比较两种分配各自找回的人工选图。拖动下方滑块或选择单期。</p>
<section class="pane">
<div class="flex"><h2>每章平均 <span class="hl" id="avg">2</span> 张</h2><button id="reset">恢复九期与两张预算</button></div>
<input id="slider" title="每章平均展示张数" type="range" min="0" max="8" value="4" step="1" aria-label="每章平均展示张数">
<div class="flex axis"><span>1 张</span><span>1.5 张</span><span>2 张</span><span>2.5 张</span><span>3 张</span></div>
<div id="stats" class="stats" aria-live="polite"></div>
</section><div class="deck"><section class="pane"><h2>展示张数与同秒命中</h2>
<div class="legend"><span><i data-c style="background:#007d72"></i>二轮分配</span><span><i data-c style="background:#526b83"></i>基础按需</span></div>
<div id="chart"></div><p class="hint">横轴为每章平均展示张数，纵轴为全片找回张数。各期独立取整，每档分别求解，个别章节的图片数量可增可减。</p></section>
<section class="pane"><h2>首图优化版的两张预算</h2><div id="vs"></div><p class="hint">同秒命中按整期去重。nDCG@3 还要求章节配对成功，优先奖励排在前面的图片。两者分开统计。</p></section></div>
<section class="pane"><h2>有选图记录的章节，在哪一步漏掉了？</h2>
<div id="breakdown"></div>
<p class="hint">使用完整前三张划分，每章只计一次。区间交并比至少 0.5。候选缺失指匹配章里没有对应的人选，排序漏选指有对应候选但没有入选前三。</p></section>
<section class="pane"><h2>逐期对照</h2>
<p class="hint">点击任一期号可筛选上方图表。前两列为人工章界 nDCG@3。后续列是自动章界同秒张数。最右列使用按发布时间回测的简化上游，显示固定两张与基础按需两种结果。</p>
<div class="wide"><table><thead><tr><th>期</th><th>历史排序</th><th>联合排序</th><th>固定两张</th><th>基础按需</th><th>二轮分配</th><th>完整三张</th><th>时间回测</th></tr></thead><tbody id="body"></tbody></table></div>
</section><footer class="note">九期数据曾用于反复试验。未选中的候选通常没有人工评价。当前数字反映对历史选图记录的复现程度，不能直接解释为读者满意率。</footer></main>
<script id="dataset" type="application/json">__PAYLOAD__</script><script>__LOGIC__</script></body></html>"""

JS = r"""
'use strict';
const el=k=>document.getElementById(k), all=JSON.parse(el('dataset').textContent);
const ep=el('episode'), slide=el('slider');
ep.innerHTML='<option value="">全部九期</option>'+all.map(r=>'<option value="'+r.v+'">'+r.v+' 期</option>').join('');
const sum=(rows,f)=>rows.reduce((a,r)=>a+f(r),0);
const avg=(rows,f)=>sum(rows,f)/rows.length;
const integer=x=>x.toLocaleString('zh-CN');
const f=x=>x.toFixed(4);
const metric=(x,title,note)=>'<div>'+title+'<strong class="value">'+x+'</strong><span class="hint">'+note+'</span></div>';
const line=(label,value)=>'<div class="k"><span>'+label+'</span><strong>'+value+'</strong></div>';
function curve(rows,idx){
 const ys=[0,1].map(j=>Array.from({length:9},(_,i)=>sum(rows,r=>r.curve[i][j].recovered)));
 const max=Math.max(...ys.flat()),min=Math.min(...ys.flat());
 const step=Math.max(1,Math.ceil((max-min)/4)),bot=Math.floor(min/step)*step;
 const x=i=>54+i*56,y=a=>213-185*(a-bot)/(step*5);
 let svg='<svg class="plot" role="img" aria-label="两种分配方法逐档比较，具体数值随滑块更新" viewBox="0 0 540 254" xmlns="http://www.w3.org/2000/svg" fill="#526864" font-size="13">';
 for(let i=0;i<=5;i++){let q=bot+i*step;svg+='<path d="M47 '+y(q)+'H515" stroke="#e2ebe6"/><text text-anchor="end" x="41" y="'+(y(q)+5)+'">'+q+'</text>'}
 svg+='<path d="M'+x(idx)+' 23V215" stroke="#007d72" stroke-dasharray="3 5"/>';
 for(let k=0;k<2;k++){
  let color=k?'#007d72':'#526b83';
  svg+='<polyline fill="none" stroke="'+color+'" stroke-width="2.4" points="'+ys[k].map((a,i)=>x(i)+','+y(a)).join(' ')+'"/>';
  ys[k].forEach((a,i)=>{svg+='<circle cx="'+x(i)+'" cy="'+y(a)+'" r="'+(i===idx?5.5:3.5)+'" fill="'+color+'" stroke="white"><title>'+ (1+i/4)+' 张，命中 '+a+'</title></circle>'});
 }
 for(let i=0;i<9;i++){svg+='<text text-anchor="middle" x="'+x(i)+'" y="238">'+(1+i/4)+'</text>'}
 svg+='<text text-anchor="middle" font-size="16" font-weight="bold" x="'+x(idx)+'" y="'+(Math.min(y(ys[0][idx]),y(ys[1][idx]))-11)+'" fill="#007d72">'+ys[1][idx]+'</text></svg>';
 return svg;
}
function draw(){
 const rows=all.filter(r=>!ep.value||r.v===ep.value), i=Number(slide.value);
 const a=key=>sum(rows,r=>r.curve[i][1][key]);
 const b=key=>sum(rows,r=>r.curve[i][0][key]);
 const hits=a('recovered'),gap=hits-b('recovered');
 el('avg').textContent=String(1+i/4);
 el('stats').innerHTML=metric(integer(a('proposed')),'二轮分配展示张数',a('chapters')+' 个自动章')+
 metric(hits+' / '+integer(a('n_labels')),'同秒找回','基础按需 '+b('recovered')+' 张，差值 '+(gap>0?'+':'')+gap)+
 metric(a('similar'),'近似找回','含同秒，前后两秒且哈希接近')+
 metric(a('typed')+' / '+sum(rows,r=>r.keys),'图文与类别命中','只查有核验记录的文字');
 el('chart').innerHTML=curve(rows,i);
 const h=[0,1,2,3].map(j=>sum(rows,r=>r.hit[j]));
 el('vs').innerHTML=line('每章固定两张',h[0]+' 张命中')+line('按需，优先新增信息',h[1]+' 张命中')+line('按需，二轮分配',h[2]+' 张命中')+line('首图命中比例',(100*avg(rows,r=>r.p1)).toFixed(1)+'%')+line('速览 nDCG@3',f(avg(rows,r=>r.ordered)))+line('完整三张同秒命中',h[3]+' 张');
 let colors=['#007d72','#cc874b','#ad5442','#6c819b'], names=['至少命中一次','排序漏选','候选缺失','章界未匹配'];
 let counts=names.map((_,k)=>sum(rows,r=>r.counts[k])),total=sum(counts,x=>x);
 el('breakdown').innerHTML='<div class="bar">'+counts.map((v,k)=>'<span style="width:'+100*v/total+'%;background:'+colors[k]+'"></span>').join('')+'</div><div class="legend">'+names.map((t,k)=>'<span><i data-c style="background:'+colors[k]+'"></i>'+t+'　<b>'+counts[k]+'</b></span>').join('')+'<span>合计 '+total+' 章</span></div>';
 el('body').innerHTML=all.map(r=>'<tr class="'+(ep.value===r.v?'on':'')+'"><td><button type="button" data-v="'+r.v+'">'+r.v+'</button></td><td>'+f(r.human[0])+'</td><td class="'+(r.human[1]>r.human[0]?'hl':'minus')+'">'+f(r.human[1])+'</td>'+r.hit.map(x=>'<td>'+x+'</td>').join('')+'<td>'+(r.rolling.join(' → ')||'—')+'</td></tr>').join('');
 return [hits,total];
}
ep.onchange=draw;slide.oninput=draw;el('reset').onclick=()=>{ep.value='';slide.value='4';draw()};
el('body').onclick=e=>{let v=e.target.dataset.v;if(v){ep.value=v;draw();window.scrollTo(0,0)}};
draw();
"""


def build():
    rows = dataset()
    encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    assert "<" not in encoded
    doc = PAGE.replace("__PAYLOAD__", encoded).replace("__LOGIC__", JS)
    run = shutil.which("node")
    assert run
    mock = """const assert=require('assert').strict;const vals=Object.create(null),window={scrollTo(){}};
    const document={getElementById(k){return vals[k]||=( {value:k==='slider'?'4':'',textContent:k==='dataset'?require('fs').readFileSync(0,'utf8'):''} ) }};
    """
    test = """assert.deepEqual(draw(),[363,420]);for(let v of ['',...all.map(a=>a.v)]){ep.value=v;for(let i=0;i<9;i++){slide.value=String(i);draw();for(let k of ['chart','stats','breakdown','vs','body'])assert(!/NaN|undefined|Infinity/.test(el(k).innerHTML));}}
    el('reset').onclick();el('body').onclick({target:{dataset:{v:'3.8'}}});assert.deepEqual(draw(),[22,34]);el('reset').onclick();assert.deepEqual(draw(),[363,420]);"""
    subprocess.run([run, "--check"], input=JS, check=True, text=True)
    subprocess.run([run, "-e", mock + JS + test], input=encoded, check=True, text=True)
    path = ROOT / "dashboard"
    path.mkdir(exist_ok=True)
    out = path / "index.html"
    out.write_text(doc, encoding="utf-8")
    assert (path.parent / "ordered/index.html").is_file()
    dump(
        ROOT / "verification/dashboard.json",
        dict(combinations=90, sha256=sha(out), javascript_test=True),
        True,
    )
    print(out.name, len(doc), "90 budget and episode combinations")


if __name__ == "__main__":
    build()
