// Evidence alignment. Source decisions stay immutable. Compare only selected frames
// from the linked chapter, and only corroborated, time-stamped OCR tracks.
function selectWithinChapter(record){
 const meta=record.edition, digest=record.digest, crop={...meta.crop};
 const norm=t=>String(t).normalize("NFKC").toLowerCase().replace(/[^\u4e00-\u9fa5a-z0-9]/g,"");
 const inside=(t,f)=>Math.max(0,f.span[0]-t,t-f.span[1]);
 const strength=f=>Math.max(0,Math.min(1,f.score))*(.65+.35*Math.min(1,f.support/5));
 const confirmed=f=>f.name&&f.span&&f.support>=2&&f.score>=.5;
 const overlap=(a,b)=>a.length>1&&b.length>1&&(a.includes(b)||b.includes(a));
 const results=[];
 const occupied=new Set(meta.hero);
 const highlights=meta.highlights.map(h=>{
   const q=digest.chapters[h.id-1],key=norm(h.title);
   const proof=q.facts.filter(confirmed);
   const agree=proof.filter(f=>norm(f.name)===key);
   const other=proof.filter(f=>!overlap(key,norm(f.name)));
   const frameEvidence=t=>{
     const primary=Math.max(0,...agree.map(f=>strength(f)*(.46*Math.exp(-inside(t,f)/4)+.22*(inside(t,f)===0)+.32*(t===f.t))));
     const alternate=Math.max(0,...other.map(f=>strength(f)*(.65*(f.t===t)+.35*(inside(t,f)===0))));
     const original=t===h.second;
     const portrait=/共鸣者/.test(q.topic);
     const quality=(portrait ? .46 : .17)*Number(original)+.052/(1+q.frames.indexOf(t));
     const strengthScore=(primary-.30*alternate)*(portrait ? .38 : 1);
     return {t,primary,alternate,value:quality+strengthScore};
   };
   const pool=q.frames.filter(t=>!occupied.has(t)).map(frameEvidence).sort((a,b)=>b.value-a.value||a.t-b.t);
   const before=frameEvidence(h.second);
   const best=pool[0]||before;
   const change=agree.length && best.primary>=.24 && best.value>before.value+.035;
   const second=change?best.t:h.second;
   occupied.add(second);
   if(!crop[second])crop[second]={x:.5,y:.5,zoom:1.03,top:0,bottom:0};
   results.push({id:h.id,name:h.title,prior:h.second,second,proof:agree.map(f=>f.t),support:agree.map(f=>f.span),before,chosen:change?best:before});
   return {...h,second};
 });
 return {...meta,crop,highlights,alignment:results};
}
// Rerank complete excerpts and their pictures using only the current recording.
// Preserve the original evidence and source order, even when several clips are in one chapter.
function alignDigest(record,edition){
 const base=record.digest;
 const goodMark=text=>['「」','《》','『』','【】','[]'].every(([a,b])=>text.split(a).length===text.split(b).length);
 const tidy=f=>goodMark(f.text)?f:{...f,text:f.text.replace(/[「」《》『』【】\[\]]/g,'')};
 const same=(a,b)=>a.t===b.t&&a.text===b.text;
 const has=(a,b)=>a.some(t=>same(t,b));
 const keepExcerpt=x=>{
   const s=x.text;
   if(x.linked||x.profile)return true;
   if(!goodMark(s)||/^(?:好的|为了|真是|说要|接下来|想必|说起|原来|然后|于是|目前我们|那就|看来|最后是|我们接着|直进行|体联动)|(?:可以这么说|不过虽说|欢迎各位|也请大家|的优化了|的基础上|的攻击时|的时候|的同时|的情况|的精神|的身影|的感受|的道路上|的状态下|的探索内容|的机会|的状态时|的体验时|的方式|的消息|的攻击下|等内容|进入到|通过.{0,8}的攻击|的使用方法|各位漂泊者们|选项之后|界面中|界面内|之间|的过程中)$/.test(s))return false;
   if(/(?:既是|不仅是)/.test(s)&&!/(?:也是|还是|更是|而且|还能|也将|也会|又是)/.test(s))return false;
   if(/^(?:这位即将|已被|作为|伴随着|除了|就让|从而|当然|至于|不知道|这种|来辅助|这次我|同时在|联动角色|谁会|能根据)|^(?:[0-9.]+版本?|近期)?新增的|^.{2,16}(?:的一个|的(?:第一|第二|最新)|开放的)[^，。]+$|(?:了非常|了无需|^这场|^这座|^那个|以下内容|的(?:主题|详情|信息|支持|设定|使用|各种|类型|数量|方法|活动唤取|挑战任务|新玩法)$)/.test(s))return false;
   if(/^(?:在|当|根据|随着|面对|伴随|从|而在|如果).{4,40}(?:时|中|后|下|前|的开放|的方案|的选择|的限制|的状态|的内容|之后|为止)$/.test(s))return false;
   return true
 };
 const chapters=base.chapters.map(q=>({...q,facts:q.facts.map(tidy),sentences:q.sentences.filter(s=>keepExcerpt(s)||base.summary.some(z=>has(z.sentences,s)))}));
 const reserved=new Set([...edition.hero,...edition.highlights.map(h=>h.second)]);
 const evidence=[];
 const summary=base.summary.map(row=>{
   const group=chapters.filter(q=>q.topic===row.topic);
   let selected=row.sentences.slice();
   // Upgrade notices with concrete operations, settings or limits outrank vague teasers.
   if(row.topic==='系统优化'){
      const pool=[];
      for(const q of group)for(const s of q.sentences){
         const x=s.text,old=has(row.sentences,s);
         const value=/\d+(?:\.\d+)?(?:级|次|秒|天|帧|个|点|%|[Kk]|Hz)|[A-Z]{2,}\s*\d*(?:\.\d+)?/.test(x);
         const op=/(?:支持|新增|开放|加入|增加|降低|提升|减少|切换|调节|调整|更改|升级|缩短|扩大|提高|选择|显示|长按|拖拽|设置|分享|导入|下载)/.test(x);
         const concrete=/(?:功能|设置|界面|画质|模式|按钮|切换|页面|预设|视角|优化|选项|上限|帧率|升级|资源|显示|操作|系统|配置|技术|下载|管理|快捷|附件|分辨率)/.test(x);
         const generic=/(?:一[次个项系列]|迎来|进行|更加|一定的|再次|相关|进一步|持续|一些|全方位|全新|也将).{0,6}(?:优化|升级|迭代|调整|方便|便捷|改进|流畅|提升)$/.test(x);
         if(!old&&(!op||!(concrete||value)||s.score<.58||/^(?:则|将|由|面对|至今|预计|可以|需要|届时|因此|这次|在此|来|该|对了|如果|伴随|最后|直|通过|其他|优化前|优化后|已)|我们|经验|提前|共计|调整前|调整后|兑换|任务|或者|活动奖励|后续版本|改进措施|大家|观看|登录|消耗|次数|情况$|完成了$|之[后前]$/.test(x)))continue;
         const merit=s.score+.14*Number(old)+.17*Number(value)+.08*Number(op)+.04*Number(concrete)+.06*Number(x.includes('「'))-.38*Number(generic);
         pool.push({q,s,merit,generic});
      }
      pool.sort((a,b)=>b.merit-a.merit||a.s.t-b.s.t);
      const pick=[],used=new Set();
      for(const z of pool){
        if(pick.length>=row.sentences.length||used.has(z.q.id))continue;
        if(z.generic&&pick.length>=2&&z.merit<.75)continue;
        pick.push(z.s);used.add(z.q.id)
      }
      if(pick.length)selected=pick.sort((a,b)=>a.t-b.t);
   }
   // Re-anchor the figure to a sentence actually displayed in the same chapter.
   const candidates=[];
   for(const q of group){
     const references=selected.filter(line=>has(q.sentences,line));
     if(!references.length)continue;
     for(const t of q.frames){
       const dist=Math.min(...references.map(s=>Math.max(0,s.t-t,t-s.end)));
       const sameTag=row.facts.some(f=>f.t===t);
       // Prefer actual agreement between the spoken entity and the on-screen name.
       const printed=q.facts.filter(f=>f.name&&f.name.length>=2&&f.support>=2&&(f.t===t||f.span&&f.span[0]<=t&&t<=f.span[1]));
       const jointly=printed.some(f=>references.some(s=>s.text.includes(f.name)));
       const time=.54*Math.exp(-dist/10)+.16*Math.exp(-dist/28);
       const value=time+.29*jointly+.06*sameTag+.105*(t===row.pic)+.08/(q.frames.indexOf(t)+1)-.35*reserved.has(t);
       candidates.push({t,dist,q,value})
     }
   }
   candidates.sort((a,b)=>b.value-a.value||a.t-b.t);
   const best=candidates[0];
   if(!best)throw Error('缺少对应章节的配图');
   reserved.add(best.t);
   const liveFacts=row.facts.filter(f=>row.topic!=='系统优化'||selected.some(s=>s.text.includes(f.name))).map(tidy);
   evidence.push({topic:row.topic,before:row.pic,after:best.t,dt:best.dist});
   return {...row,facts:liveFacts,sentences:selected,pic:best.t,chapter:best.q.id}
 });
 return {...base,chapters,summary,evidence};
}
function assembleIndex(source){
 const out={};
 for(const [k,z] of Object.entries(source)){
    const edition=selectWithinChapter(z),digest=alignDigest(z,edition);
    out[k]={...z,edition,digest}
 }
 return out;
}
