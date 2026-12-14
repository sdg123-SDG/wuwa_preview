// Gold dust, a pair of standing waves and a near layer of turning petals.
(()=>{
 const c=document.querySelector('#sky'),ctx=c.getContext('2d'),button=document.querySelector('#motion');
 if(!ctx){button.hidden=true;return}
 let w,h,dpr,dust,petals,t=0,last=0,frame=0,inside=true,px=.68,py=.52,tx=px,ty=py;
 const low=matchMedia('(prefers-reduced-motion:reduce)');
 let enabled=!low.matches;
 try{const pref=localStorage.getItem('tidal-motion');if(pref!==null&&!low.matches)enabled=pref==='on'}catch{}
 const pi=Math.PI,tau=pi*2,sin=Math.sin,cos=Math.cos;
 const seed=()=>Math.random();
 const soft=(color)=>{
  const e=document.createElement('canvas');e.width=e.height=72;
  const b=e.getContext('2d'),g=b.createRadialGradient(36,36,0,36,36,36);
  [ [0,1],[.09,.95],[.23,.36],[.45,.13],[1,0] ].forEach(([r,a])=>g.addColorStop(r,'rgba('+color+','+a+')'));
  b.fillStyle=g;b.fillRect(0,0,72,72);return e
 };
 const glow=[soft('255,217,150'),soft('166,210,255'),soft('242,232,255')];
 function resize(){
  dpr=Math.min(1.7,window.devicePixelRatio||1);w=c.clientWidth;h=c.clientHeight;
  c.width=w*dpr;c.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);
  dust=Array.from({length:Math.round(w/7.4)+52},(_,i)=>({x:seed(),y:seed(),speed:5+seed()*11,r:1.7+seed()**2*6,angle:seed()*tau,z:i%3,col:i%4===1?1:i%7===2?2:0}));
  petals=Array.from({length:w<700?6:13},()=>({x:seed(),y:seed(),speed:10+seed()*16,r:3+seed()*6,phase:seed()*tau}));
  draw()
 }
 function sparkle(x,y,r){
  ctx.beginPath();ctx.moveTo(x,y-r);ctx.quadraticCurveTo(x+.25,y-.4,x+r*.68,y);ctx.quadraticCurveTo(x+.25,y+.3,x,y+r);ctx.quadraticCurveTo(x-.25,y+.3,x-r*.68,y);ctx.quadraticCurveTo(x-.25,y-.3,x,y-r);ctx.fill()
 }
 function strand(){
  const tint=ctx.createLinearGradient(0,0,w,0);['#fbd99c','#b9ac90','#b6cbff','#fff1b9','#fbe7bc','#b0c7f5'].forEach((s,i)=>tint.addColorStop(i/5,s));
  ctx.strokeStyle=tint;ctx.fillStyle='#ffdfac';
  const line=(f,j)=>h*(.929-.046*cos(f*6.7+t*.14)+.039*sin(f*9.6+.2*t)+.008*sin(f*17-t*.23))+j*h*.0048*sin(f*8.4+t*.18-.65)+Math.abs(j)*h*.001;
  for(let j=-8;j<=8;j++){
   ctx.beginPath();ctx.globalAlpha=j===0?.36:j===-4?.22:.075;
   ctx.lineWidth=j===0?.86:.55;
   for(let i=0;i<=144;i++){let f=i/144;ctx.lineTo(f*w,line(f,j))}
   ctx.stroke()
  }
  for(let j=0;j<Math.min(600,w*.5);j++){
    let f=(j*.618+t*(.001+j%7*.0006))%1;
    let y=line(f,5*sin(j*4.14))+cos(j*11.37+t*.2)*h*.026;
    ctx.globalAlpha=.21+.21*sin(j*7.67+t);
    ctx.fillRect(f*w,y,1.25,1.25)
  }
  for(let j=0;j<7;j++){
   const f=(.093+j*.174+t*.008)%1;
   ctx.globalAlpha=.67;ctx.drawImage(glow[0],w*f-13,line(f,0)-13,26,26)
  }
 }
 function draw(){
  ctx.clearRect(0,0,w,h);ctx.globalCompositeOperation='lighter';
  px+=(tx-px)*.045;py+=(ty-py)*.045;
  strand();
  ctx.fillStyle='#ffedc8';
  dust.forEach((p,i)=>{
   let x=(p.x*w+t*p.speed*.65+25*sin(p.angle+t*.24)+(px-.5)*p.z*18+w)%(w+20)-10,
       y=((p.y*h-t*p.speed+15*sin(p.angle+.17*t)+(py-.5)*p.z*16)%(h+16)+h+16)%(h+16)-8;
   let a=.24+.58*(.5+.5*sin(p.angle+t*(.6+p.z*.3)));
   if((x/w<.48&&y/h>.26&&y/h<.73)||(x/w>.59&&x/w<.76&&y/h<.52))a*=.38;
   ctx.globalAlpha=a;ctx.drawImage(glow[p.col],x-p.r,y-p.r,p.r*2,p.r*2);
   if(i%16===0){ctx.globalAlpha=a*.93;sparkle(x,y,p.r*1.13)}
  });
  ctx.globalCompositeOperation='source-over';
  petals.forEach(p=>{
    let x=((p.x*w-t*p.speed+38*sin(t*.33+p.phase)+(px-.5)*41)%(w+36)+w+36)%(w+36)-18;
    let y=(p.y*h+t*p.speed*.36+9*sin(t*.85+p.phase)+h)%(h+30)-15;
    if(x/w<.46&&y/h>.23&&y/h<.77)return;
    ctx.save();ctx.translate(x,y);ctx.rotate(p.phase+.63*t);ctx.scale(1,.18+.64*Math.abs(cos(p.phase+t*.9)));
    const r=p.r;ctx.globalAlpha=.32+.22*sin(p.phase+t*.38);
    const g=ctx.createLinearGradient(-r,0,r,0);g.addColorStop(0,'#fff6e4');g.addColorStop(1,'#c5bcff6e');
    ctx.fillStyle=g;ctx.beginPath();ctx.moveTo(-r,0);ctx.quadraticCurveTo(-r*.55,-r*.98,r,0);ctx.quadraticCurveTo(-r*.26,r*.68,-r,0);ctx.fill();
    ctx.restore()
  });
  ctx.globalAlpha=1
 }
 function tick(now){
  if(now-last>=31){t+=Math.min(.052,(now-last)*.001);last=now;draw()}
  frame=requestAnimationFrame(tick)
 }
 function run(){
  cancelAnimationFrame(frame);last=performance.now();
  button.setAttribute('aria-pressed',String(enabled));button.title=enabled?'关闭动态粒子':'开启动画粒子';
  if(enabled&&inside&&!document.hidden)frame=requestAnimationFrame(tick)
 }
 button.onclick=()=>{enabled=!enabled;try{localStorage.setItem('tidal-motion',enabled?'on':'off')}catch{}run()};
 low.addEventListener('change',()=>{enabled=!low.matches;run()});
 document.addEventListener('visibilitychange',run);
 document.querySelector('.hero').addEventListener('pointermove',e=>{tx=e.clientX/w;ty=e.clientY/h},{passive:true});
 new IntersectionObserver(([entry])=>{inside=entry.isIntersecting;run()}).observe(c);
 window.addEventListener('resize',resize);resize();run()
})();
