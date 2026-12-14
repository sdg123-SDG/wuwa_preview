'use strict';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const icons={
 search:'<circle cx="10.7" cy="10.7" r="7.6"/><path d="m16.4 16.4 5 5"/>',
 sparkle:'<path d="M12 2l1.7 6.7L20 11l-6.3 2.3L12 20l-2-6.7L4 11l6-2.3Z M20 2v5m-2.5-2.5h5M4 16v6m-3-3h6"/>',
 play:'<path d="M6 4.6Q6 3.2 7.4 4l12.1 7.3q1 .7 0 1.4L7.4 20Q6 20.8 6 19.4Z" fill="currentColor" stroke-width="1.1"/>',
 left:'<path d="m15.5 5-7 7 7 7"/>',right:'<path d="m8.5 5 7 7-7 7"/>',down:'<path d="M5 9l7 7 7-7"/>',up:'<path d="M12 21V3m-7 7 7-7 7 7"/>',
 close:'<path d="m5 5 14 14M5 19 19 5"/>',menu:'<path d="M3 6h18M3 12h18M3 18h18"/>',
 arrow:'<path d="M2.5 12h19M15 5.5l6.5 6.5-6.5 6.5"/>',go:'<path d="M5 19 19 5M7 5h12v12"/>',
 time:'<circle cx="12" cy="12" r="9.3"/><path d="M12 6.4v6l4.1 2.5"/>',
 stack:'<path d="m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
 info:'<circle cx="12" cy="12" r="9.4"/><path d="M12 11v6M12 7v.3"/>',
 copy:'<rect x="8" y="8" width="13" height="13" rx="2"/><path d="M15 5V4a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h1"/>',
 zoom:'<circle cx="10" cy="10" r="7"/><path d="m15.5 15.5 6 6M7 10h6m-3-3v6"/>'
};
const icon=k=>'<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">'+icons[k]+'</svg>';
const esc=t=>String(t??'').replace(/[&<>"']/g,x=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const pad=n=>String(n).padStart(2,'0'), clock=t=>pad(Math.floor(t/60))+':'+pad(t%60);
/* @include align.js */
const catalog=assembleIndex(window.ARCHIVE);
const versions=Object.keys(catalog).sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
let v,offline;
const photos=new Map();
function photoURL(k,t){
 const key=k+'-'+t;
 if(photos.has(key))return photos.get(key);
 const payload=document.getElementById('pic-'+key);
 if(!payload)throw Error('缺少画面 '+key);
 const b=payload.textContent;
 let bytes;
 if(Uint8Array.fromBase64){bytes=Uint8Array.fromBase64(b)}
 else{ const raw=atob(b);bytes=new Uint8Array(raw.length);for(let n=0;n<raw.length;n++)bytes[n]=raw.charCodeAt(n) }
 const url=URL.createObjectURL(new Blob([bytes],{type:'image/jpeg'}));photos.set(key,url);return url
}
const still=t=>photoURL(v,t);
function trimPhotos(){
 for(const [k,url] of photos){
  if(k.startsWith(v+'-')||versions.some(z=>k===z+'-'+catalog[z].edition.hero[0]))continue;
  URL.revokeObjectURL(url);photos.delete(k)
 }
}
function hrefFor(k,part='top'){return '#v='+k+'&at='+part}
function markPlace(part){history.replaceState(null,'',hrefFor(v,part))}
function coverTop(){
 const key=location.hash;
 const reset=()=>{if(location.hash===key){window.scrollTo({left:0,top:0,behavior:'instant'});setNav()}};
 reset();
 requestAnimationFrame(()=>{reset();requestAnimationFrame(reset)})
}
function openVersionList(){
 openBox('选择前瞻版本',`<div id="editions">${versions.slice().reverse().map(k=>`<a class="edition" data-ver="${k}" href="${hrefFor(k)}" aria-current="${k===v}"><img src="${photoURL(k,catalog[k].edition.hero[0])}" alt=""><b>${k}</b><small>${esc(catalog[k].edition.name)}</small></a>`).join('')}</div>`)
}
let ed,D,Q,topicNames,group,allFrames,codes,activeTopic,gFrames,modalFrames=[],idx=0,art=0,limit=12,filter='全部',toastTimer;
const byId=id=>Q.find(q=>q.id===Number(id)), bySec=t=>Q.find(q=>t>=q.start&&t<q.end);
const popup=$('#popup'),panel=$('#panel');
const videoUrl=t=>'https://www.bilibili.com/video/'+ed.bv+'/?t='+Math.trunc(t);
const slug=s=>String(s).toLowerCase().replace(/\s/g,'');
const reduced=matchMedia('(prefers-reduced-motion:reduce)');
const timeBtn=(t,end)=>`<button class="time" data-play="${t}" title="从 ${clock(t)} 回看原片">${icon('play')}${clock(t)}${end?' – '+clock(end):''}</button>`;
const scrollToId=(id,instant=false)=>document.getElementById(id)?.scrollIntoView({block:'start',behavior:instant||reduced.matches?'instant':'smooth'});
function toast(s){clearTimeout(toastTimer);$('#toast').textContent=s;$('#toast').classList.add('on');toastTimer=setTimeout(()=>$('#toast').classList.remove('on'),2100)}
async function copy(txt){
 try{await navigator.clipboard.writeText(txt)}
 catch{
  const el=document.createElement('textarea');el.value=txt;el.style.cssText='position:fixed;left:0;top:0;opacity:0';document.body.append(el);
  el.select();let ok=false;try{ok=document.execCommand('copy')}catch{}el.remove();
  if(!ok){openBox('请选中文字复制','<p class="explain" style="user-select:all;white-space:pre-wrap">'+esc(txt)+'</p>');return}
 }
 toast(txt.includes('\n')?'本期兑换码已复制':'已复制 '+txt)
}
function dialogExit(){
 const player=$('video');if(player){player.pause();player.removeAttribute('src');player.load()}
 panel.replaceChildren();document.body.classList.remove('lock')
}
function closeBox(){if(popup.open){popup.close();dialogExit()}}
function openBox(title,body,style=''){
 if(popup.open)dialogExit();
 popup.className=style;$('#popupName').textContent=title;popup.setAttribute('aria-labelledby','popupName');panel.innerHTML=body;
 document.body.classList.add('lock');if(!popup.open)popup.showModal();popup.scrollTop=0;
}
popup.addEventListener('cancel',e=>{e.preventDefault();closeBox()});
popup.addEventListener('click',e=>{if(e.target===popup){const r=popup.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)closeBox()}});
$('.close').onclick=closeBox;
function setHero(i){
 art=(i+ed.hero.length)%ed.hero.length;
 $$('#scenery img').forEach((el,n)=>{el.classList.toggle('active',n===art);if(n===art&&!el.getAttribute('src'))el.src=still(ed.hero[n])});
 $$('#slides button').forEach((el,n)=>{el.classList.toggle('active',n===art);el.setAttribute('aria-pressed',n===art)})
}
function portraitX(el,r){
 const x0=.5+(r.x-.5)*.26;
 if(!el.naturalWidth)return x0;
 if(el.dataset.focus)return +el.dataset.focus;
 const w=196,h=110,c=document.createElement('canvas');c.width=w;c.height=h;
 const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(el,0,0,w,h);
 const a=ctx.getImageData(0,0,w,h).data,cols=new Float32Array(w);
 for(let y=21;y<77;y++)for(let x=5;x<w-5;x++){
  const i=(y*w+x)*4,R=a[i],G=a[i+1],B=a[i+2],m=(R+G*2+B)*.25;
  const hi=Math.min(1,Math.max(0,(m-38)/125));
  const texture=Math.min(1,(Math.abs(G-a[i+5])+Math.abs(G-a[i+1+w*4]))/53);
  const hue=R-G,blush=R-B;
  const warm=(R>105&&G>54&&hue>7&&hue<78&&blush>7&&blush<107);
  const weight=(.5+.5*Math.exp(-.5*((y-43)/17)**2));
  cols[x]+=weight*(.18*hi+.49*texture+.30*hi*texture+(warm ? .52 : 0));
 }
 let best=0,center=x0;
 for(let x=46;x<w-46;x+=2){
  let val=0;
  for(let j=x-42;j<x+42;j++)val+=cols[j]*(1-((j-x)/42)**2);
  val*=Math.exp(-3.3*(x/w-.5)**2-1.35*(x/w-r.x)**2);
  if(val>best){best=val;center=x/w}
 }
 const x=.26*x0+.74*center;el.dataset.focus=x;return x
}
function coverSize(){
 const mobile=innerWidth<=650,box=$('#scenery').getBoundingClientRect();
 $$('#scenery img').forEach((el,i)=>{
  const r=ed.crop[ed.hero[i]];
  if(!el.complete||!el.naturalWidth)el.onload=()=>{el.onload=null;coverSize()};
  const width=Math.max(box.width*.87,box.height*16/9*Math.max(r.zoom,mobile?1.14:1.21));
  const xAim=box.width*(mobile?.50:.68),yAim=box.height*(mobile?.47:.43);
  const xFocus=mobile ? portraitX(el,r) : r.x;
  const left=Math.min(box.width*.34,Math.max(box.width-width,xAim-xFocus*width));
  const imageHeight=width*9/16;
  const offset=Math.max(imageHeight*r.top,Math.min(imageHeight*(1-r.bottom)-box.height,(mobile ? Math.min(r.y,.52) : r.y)*imageHeight-yAim));
  const pos=Math.min(100,100*offset/Math.max(1,imageHeight-box.height));
  el.style.cssText=`width:${width}px;left:${left}px;object-position:50% ${pos}%`;
 })
}
function fitTitles(){
 const names=$$('.feature strong');
 for(const el of names)el.classList.toggle('tight',el.textContent.length>7);
 const clipped=names.filter(el=>el.scrollWidth>el.clientWidth+1);
 for(const el of clipped)el.classList.add('tight')
}
function renderHero(){
 document.title=ed.name+' · 鸣潮 '+v+' 前瞻 | 潮汐档案';
 $('#name').textContent=ed.name;$('#name').classList.toggle('long',ed.name.length>7);
 $('#heroVer').textContent='VER. '+v;
 $('#versions').innerHTML='Ver. '+v+(versions.length>1?icon('down'):'');
 $('#versions').title=versions.length>1?'切换前瞻版本':'生成说明';$('#versions').setAttribute('aria-label',versions.length>1?'切换版本，当前 '+v:'生成说明');
 $('#details').innerHTML=`<span>《鸣潮》${v} 版本前瞻</span><i></i><span>${icon('time')}${clock(D.duration)}</span><i></i><span>${icon('stack')}${Q.length} 个章节</span>`;
 $('#scenery').innerHTML=ed.hero.map((t,i)=>`<img alt="" ${i===0?'fetchpriority="high"':''}>`).join('');
 $('#slides').innerHTML=ed.hero.map((_,i)=>`<button data-art="${i}" aria-label="第 ${i+1} 张封面"></button>`).join('');
 coverSize();setHero(0);setTimeout(()=>$('#scenery').classList.add('ready'),700);
 $('.prev').onclick=()=>setHero(art-1);$('.next').onclick=()=>setHero(art+1);
 $('#watch').title='在哔哩哔哩打开原片，跳过待机画面';$('#watch').onclick=()=>watch(Q.find(c=>c.topic!=='待机倒计时')?.start||0);
 $('#featured').innerHTML=ed.highlights.map(h=>{
   const q=byId(h.id),s=h.second,r=ed.crop[s],name=h.title;
   const pos=Math.round(100*r.x)+'%',zoom=Math.min(1.55,1.035*r.zoom);
   return `<button class="feature" data-ch="${q.id}" style="--pos:${pos};--zoom:${zoom}" title="${esc(name)} · 配图 ${clock(s)}"><img src="${still(s)}" alt=""><span class="stamp">${icon('play')}${clock(q.start)}</span><span class="kind">${esc(h.kind)}</span><strong class="${name.length>7?'tight':''}">${esc(name)}</strong><span class="go">${icon('go')}</span></button>`
 }).join('');
 fitTitles()
}
function photo(t,g=false){return `<button class="shot" data-frame="${t}" ${g?'data-wall="1"':''} aria-label="查看${esc(bySec(t).topic)} ${clock(t)} 的截图"><img loading="lazy" decoding="async" src="${still(t)}" alt="${esc(bySec(t).title)}"><span class="stamp">${clock(t)}</span><span class="expand">${icon('zoom')}</span></button>`}
function chapter(q){
 const title=q.title===q.topic&&group[q.topic].length>1? q.title+' · '+pad(group[q.topic].indexOf(q)+1) : q.title;
 return `<article class="chapter" id="ch-${q.id}">
 <div class="rowTitle"><small>${pad(q.id)}</small><h3>${esc(title)}</h3>${timeBtn(q.start,q.end)}</div>
 ${q.sentences.length?`<div class="sentences" aria-label="字幕摘录">${q.sentences.map(s=>`<button data-play="${s.t}" title="回看这句字幕">${esc(s.text)}<span class="when">${clock(s.t)}</span></button>`).join('')}</div>`:''}
 ${q.facts.length?`<div class="facts" aria-label="画面信息">${q.facts.map(f=>`<button class="proof" data-proof="${f.t}" title="查看文字所在的原图 · ${clock(f.t)}"><i>${esc(f.type)}</i>${esc(f.text)}</button>`).join('')}</div>`:''}
 <div class="frames" data-n="${q.frames.length}">${q.frames.map(t=>photo(t)).join('')}</div></article>`
}
function selectTopic(n,move=false){
 activeTopic=n;const label=topicNames[n],items=group[label];
 $$('.topic-chip').forEach((b,k)=>b.setAttribute('aria-pressed',+b.dataset.topic===n));
 const menu=$('#topicList'),tab=$('.topic-chip[aria-pressed=true]');
 menu.scrollLeft=tab.offsetLeft-(menu.clientWidth-tab.clientWidth)/2;
 if(tab.offsetTop-menu.offsetTop<menu.scrollTop||tab.offsetTop+tab.offsetHeight-menu.offsetTop>menu.scrollTop+menu.clientHeight)menu.scrollTop=tab.offsetTop-menu.offsetTop-30;
 if(n<0){
  $('#topicIntro').innerHTML=n===-2?'整期速读<small>点时间回看，点标签核对原图</small>':'全部章节<small>按视频时间排列</small>';
  $('#chapters').innerHTML=n===-2?brief():allList();
  $('#chapterNext').innerHTML=n===-2?'<button class="chapter-nav" data-topic="-1">查看全部章节 '+icon('arrow')+'</button>':'<button class="chapter-nav" data-topic="-2">返回整期速读 '+icon('up')+'</button>';
  if(move)scrollToId('reader',true);
  return
 }
 $('#topicIntro').innerHTML=esc(label)+'<small>'+items.length+' 个章节 · '+items.reduce((s,q)=>s+q.frames.length,0)+' 张画面</small>';
 $('#chapters').innerHTML=items.map(chapter).join('');
 $('#chapterNext').innerHTML=[-1,1].map(d=>{const i=(n+d+topicNames.length)%topicNames.length;return `<button class="chapter-nav" data-topic="${i}">${d===-1?icon('left'):''}${esc(topicNames[i])}${d===1?icon('right'):''}</button>`}).join('');
 if(move)scrollToId('reader',true)
}
function gotoChapter(id){
 closeBox();const q=byId(id);if(!q)return;
 selectTopic(topicNames.indexOf(q.topic));markPlace('ch-'+q.id);
 scrollToId('ch-'+q.id,true);setNav()
}
// Extract a compact reading view. Every line links back to a model chapter.
// No title or text from the manually annotated timeline is used.
function brief(){
 const rows=[];
 for(const row of D.summary){
  const label=row.topic,i=topicNames.indexOf(label),chosen=row.sentences,tags=row.facts,pic=row.pic;
  rows.push(`<article class="brief">
    <div class="brief-copy"><button class="brief-title" data-topic="${i}">${esc(label)}${icon('go')}</button>
    <div class="sentences">${chosen.map(s=>`<button data-play="${s.t}"><span>${esc(s.text)}</span><span class="when">${clock(s.t)}</span></button>`).join('')}</div>
    ${tags.length?`<div class="facts">${tags.sort((a,b)=>a.t-b.t).map(f=>`<button class="proof" data-proof="${f.t}" title="核对${esc(f.type)} · ${clock(f.t)}">${esc(f.text)}</button>`).join('')}</div>`:''}</div>
    <div class="brief-pic">${photo(pic)}</div>
    </article>`);
 }
 return rows.join('');
}
function allList(){
 return Q.map(q=>`<button class="chron" data-ch="${q.id}"><small>${pad(q.id)}</small><img src="${still(q.frames[0])}" alt="" loading="lazy"><span>${esc(q.title)}<em>${esc(q.title!==q.topic?q.topic:q.sentences[0]?.text??q.facts[0]?.text??(q.frames.length+' 张画面'))}</em></span><time>${clock(q.start)}</time>${icon('right')}</button>`).join('')
}
function reader(){
 $('#size').textContent=Q.length+' 章';
 $('#topicList').innerHTML=`<button class="topic-chip" data-topic="-2">${icon('sparkle')}整期速读</button><button class="topic-chip" data-topic="-1">${icon('stack')}全部章节<em>${Q.length}</em></button>`+topicNames.map((t,i)=>`<button class="topic-chip" data-topic="${i}"><small>${pad(i+1)}</small>${esc(t)}<em>${group[t].length}</em></button>`).join('');
 selectTopic(-2)
}
function gallery(reset=true){
 if(reset)limit=12;
 $$('#filters button').forEach(el=>el.setAttribute('aria-pressed',el.dataset.filter===filter));
 gFrames=filter==='全部'?allFrames:group[filter].flatMap(q=>q.frames);
 $('#stillCount').textContent=gFrames.length+' 张画面';
 $('#wall').innerHTML=gFrames.slice(0,limit).map(t=>photo(t,true)).join('');
 $('#morePics').hidden=gFrames.length<=limit;$('#morePics').innerHTML='显示更多（'+Math.min(limit,gFrames.length)+' / '+gFrames.length+'）'+icon('down')
}
function showImage(t,sequence,source=false){
 modalFrames=sequence;idx=sequence.indexOf(t);const q=bySec(t),multi=sequence.length>1;
 const caption=(source?'画面文字出处':'关键帧')+'  /  '+q.title+'  ·  '+clock(t);
 openBox(caption,`<div class="stage"><img src="${still(t)}" alt="${esc(caption)}">${multi?`<button class="iconbtn" id="previous" aria-label="上一张">${icon('left')}</button><button class="iconbtn" id="following" aria-label="下一张">${icon('right')}</button>`:''}</div>
 <div class="image-bottom"><span>${multi?pad(idx+1)+' / '+sequence.length:clock(t)}</span><button data-ch="${q.id}">查看本章</button><i></i>${timeBtn(t)}<a href="${still(t)}" target="_blank" rel="noopener" title="在新窗口打开原图" ${offline?'hidden':''}>${icon('go')}</a></div>`,'media');
 if(multi){$('#previous').onclick=()=>step(-1);$('#following').onclick=()=>step(1)}
}
function step(d){showImage(modalFrames[(idx+d+modalFrames.length)%modalFrames.length],modalFrames)}
function watch(t){window.open(videoUrl(t),'_blank','noopener,noreferrer')}
function tickets(){
 const cs=Q.filter(q=>q.facts.some(f=>f.type==='兑换码'));
 codes=cs.flatMap(q=>q.facts.filter(f=>f.type==='兑换码').map(f=>f.text));
 $('#copyAll').hidden=!codes.length;
 $('#tickets').innerHTML=cs.map((q,i)=>{
  const code=q.facts.find(f=>f.type==='兑换码'),date=q.facts.find(f=>f.type==='日期'),t=code?.t??q.frames[0];
  const rewards=q.facts.filter(f=>f.type==='奖励').map(f=>f.text);
  return `<article class="ticket"><button class="code-image" data-proof="${t}" aria-label="核对第 ${i+1} 组原图"><img loading="lazy" alt="前瞻画面 ${clock(t)}" src="${still(t)}"><span>${icon('zoom')}</span></button><div class="code-top"><span>GIFT  /  ${pad(i+1)}</span>${timeBtn(t)}</div>
   <strong>${code?esc(code.text)+`<button class="iconbtn" aria-label="复制第${i+1}组兑换码" data-copy="${esc(code.text)}">${icon('copy')}</button>`:'请查看原图'}</strong>
   <p>${rewards.length?'奖励摘录　'+esc(rewards.join(' · ')):'奖励见前瞻画面'}</p>
   <button class="proof-link" data-proof="${t}"><span>${esc(date?.text||'核对原始画面')}</span>${icon('zoom')}</button></article>`
 }).join('')||'<p>本期没有可核验的兑换码。</p>';
 $('#copyAll').onclick=()=>copy(codes.join('\n'))
}
function search(){
 openBox('搜索本期',`<input type="search" id="search" placeholder="搜索角色、活动、奖励或字幕…" aria-label="搜索章节和画面文字" autocomplete="off" maxlength="80"><div id="results"></div>`);
 const input=$('#search');input.focus();
 const render=()=>{
  const key=slug(input.value),matches=[];
  for(const q of Q){
   const fields=[q.title,q.topic,...q.facts.map(f=>f.text),...q.sentences.map(s=>s.text),clock(q.start)];
   const i=fields.findIndex(f=>slug(f).includes(key));if(i<0)continue;
   matches.push(`<button class="result" data-ch="${q.id}"><img loading="lazy" src="${still(q.frames[0])}" alt=""><div>${esc(q.title)}<small>${esc(i>1?fields[i]:q.sentences[0]?.text||q.topic)}</small></div><span>${clock(q.start)}</span></button>`)
  }
  $('#results').innerHTML=matches.join('')||'<div class="note">没有找到相符的章节，试试更短的关键词。</div>';$('#results').scrollTop=0
 };
 input.oninput=render;input.onkeydown=e=>{if(e.key==='Enter'&&!e.isComposing)$('#results button')?.click()};render()
}
function about(){
 const timeBtnSource=t=>`<button class="time" data-frame="${t}">${icon('zoom')}${clock(t)}</button>`;
 openBox('全自动速览 · 生成说明',`<div class="explain"><p>《鸣潮》${v} 前瞻共 ${clock(D.duration)}。本页收录 ${Q.length} 个自动章节、${allFrames.length} 张入选画面与 ${codes.length} 组通过跨帧检查的兑换码。</p>
 <p><strong>01　画面识别与归类</strong><br>OpenOCR 识别原片中的字幕与版面文字，再用分类器判断 17 类信息。带类别的文字可以点开，核对当时的原图。</p>
 <p><strong>02　主题识别与章节切分</strong><br>ASRF 结合逐秒画面、音频、文字和信息类型识别章节。正文从字幕中抽取关键句，按预测主题归组。点句末时间即可回看。</p>
 <p><strong>03　选图与排版</strong><br>排序模型比较同一章节的候选画面，降低重复后每章保留 1 至 3 张。封面结合前后镜头、主体位置和文字遮挡排序，降低转场和重复背景的优先级。看点根据章节信息、摘要、图片质量和主题覆盖自动排序，卡片在同章入选帧中优先匹配同名文字出现的时间，速读配图优先贴近所引字幕。</p>
 <p><strong>04　封面与看点出处</strong><br>封面原图　${ed.hero.map(s=>timeBtnSource(s)).join('　')}<br>看点原图　${ed.highlights.map(h=>timeBtnSource(h.second)).join('　')}</p>
 <p>标题由节目介绍字幕和画面文字相互核对。重复出现的疑难字还会比对字形。速读使用词频、句间相似度和语句结构抽取字幕，同一段介绍可省略中间的插句，标点会自动整理。系统优化优先展示明确的操作、功能与数值。没有人工选图、指定看点或逐期改写。</p>
 <p>章节、字幕与信息标签均可能有误，摘句也可能不完整。整套流程没有使用大语言模型。回看原片需联网，兑换码只作历史记录。前瞻视频与画面版权归原权利人所有。</p>
 <p><a target="_blank" rel="noopener noreferrer" href="${videoUrl(0)}">查看哔哩哔哩原片 ${icon('go')}</a></p></div>`)
}
function menu(open){
 $('#bar').classList.toggle('expanded',open);$('#burger').setAttribute('aria-expanded',open);
 $('#burger').innerHTML=icon(open?'close':'menu');$('#burger').setAttribute('aria-label',open?'关闭导航':'打开导航')
}
function setNav(){
 const bottom=window.scrollY+innerHeight>=document.documentElement.scrollHeight-5;
 const sec=bottom?'codes':['codes','gallery','reader','top'].find(k=>$('#'+k).getBoundingClientRect().top<Math.min(240,innerHeight*.32))||'top';
 $$('#nav a').forEach(el=>{const current=el.hash==='#'+sec;el.classList.toggle('current',current);if(current)el.setAttribute('aria-current','location');else el.removeAttribute('aria-current')});
 $('#bar').classList.toggle('solid',scrollY>40);$('#toTop').hidden=scrollY<innerHeight;
 $('#progress').style.width=100*scrollY/Math.max(document.documentElement.scrollHeight-innerHeight,1)+'%'
}
function setup(update=false){
 $$('[data-icon]').forEach(el=>el.innerHTML=icon(el.dataset.icon));
 renderHero();reader();
 $('#filters').innerHTML=['全部',...topicNames].map(t=>`<button class="chip" data-filter="${esc(t)}">${esc(t)}</button>`).join('');
 gallery();tickets();if(update)return;
 $('#toTop').onclick=()=>{scrollToId('top');markPlace('top')};
 $('#morePics').onclick=()=>{limit+=12;gallery(false)};
 $('#about').onclick=about;$('#findBtn').onclick=search;$('#versions').onclick=versions.length>1?openVersionList:about;
 $('#burger').onclick=()=>menu(!$('#bar').classList.contains('expanded'));
 document.addEventListener('click',e=>{
  if(!e.target.closest('#burger')&&$('#bar').classList.contains('expanded'))menu(false);
  const edition=e.target.closest('a[data-ver]');
  if(edition&&!e.ctrlKey&&!e.metaKey&&!e.shiftKey&&!e.altKey){
   e.preventDefault();const k=edition.dataset.ver;
   if(k!==v){history.pushState(null,'',hrefFor(k));mount(k)}else{closeBox();markPlace('top')}
   coverTop();return
  }
  const nav=e.target.closest('a[href="#top"],a[href="#gallery"],a[href="#codes"]');
  if(nav){e.preventDefault();const part=nav.hash.slice(1);markPlace(part);scrollToId(part);return}
  const a=e.target.closest('a[href="#reader"]');
  if(a){e.preventDefault();selectTopic(a.classList.contains('more')?-1:-2);markPlace('reader');scrollToId('reader');return}
  const el=e.target.closest('button');if(!el)return;
  const d=el.dataset;
  if(d.ch)gotoChapter(d.ch);
  else if(d.topic!==undefined){selectTopic(+d.topic,true);markPlace('reader')}
  else if(d.play)watch(+d.play);
  else if(d.frame)showImage(+d.frame,d.wall?gFrames:group[bySec(+d.frame).topic].flatMap(q=>q.frames));
  else if(d.proof)showImage(+d.proof,[+d.proof],true);
  else if(d.copy)copy(d.copy);
  else if(d.filter){filter=d.filter;gallery()}
  else if(d.art!==undefined)setHero(+d.art)
 });
 document.addEventListener('keydown',e=>{
  if(e.key==='Escape')menu(false);
  if(popup.open){
   if($('#following')&&['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();step(e.key==='ArrowLeft'?-1:1)}
  }else if(e.key==='/'&&!e.ctrlKey&&!e.altKey&&!e.metaKey){e.preventDefault();search()}
 });
 let start=null;
 $('#panel').addEventListener('touchstart',e=>{start=e.touches.length===1?e.touches[0].clientX:null},{passive:true});
 $('#panel').addEventListener('touchend',e=>{if(start===null||!$('#following'))return;const d=e.changedTouches[0].clientX-start;if(Math.abs(d)>66)step(d>0?-1:1);start=null},{passive:true});
 window.addEventListener('scroll',setNav,{passive:true});window.addEventListener('resize',()=>{coverSize();fitTitles();setNav();if(innerWidth>920)menu(false)});
 window.addEventListener('hashchange',route);
}
function mount(k){
 if(!versions.includes(k))throw Error('未知期号');
 const first=!v;
 closeBox();menu(false);
 v=k;offline=window.INLINE=catalog[k];D=offline.digest;ed=offline.edition;Q=D.chapters;
 filter='全部';art=0;idx=0;limit=12;modalFrames=[];clearTimeout(toastTimer);$('#toast').classList.remove('on');
 group=Object.create(null);for(const q of Q)(group[q.topic]??=[]).push(q);
 topicNames=Object.keys(group);allFrames=Q.flatMap(q=>q.frames);
 $('#scenery').classList.remove('ready');
 setup(!first);trimPhotos();
 $('#topicList').scrollTop=0;$('#topicList').scrollLeft=0;$('.gbar').scrollLeft=0;
 setNav()
}
function route(){
 const hash=location.hash.slice(1),params=new URLSearchParams(hash);
 const candidate=params.get('v')||new URLSearchParams(location.search).get('v');
 const ver=versions.includes(candidate)?candidate:(hash&&v||versions.at(-1));
 const section=params.get('at')||(/^(top|reader|gallery|codes|ch-\d+)$/.test(hash)?hash:'top');
 if(v!==ver)mount(ver);
 if(/^ch-\d+$/.test(section)&&byId(+section.slice(3)))gotoChapter(+section.slice(3));
 else if(section==='top'){coverTop()}
 else if(['reader','gallery','codes'].includes(section)){if(section==='reader')selectTopic(-2);scrollToId(section,true)}
 setNav()
}
try{history.scrollRestoration='manual';route();document.fonts?.ready.then(fitTitles)}
catch(err){console.error(err);$('#error').hidden=false;$('#content').hidden=true;$('#error').innerHTML='速览未能载入。<a href="">重新加载</a>'}
