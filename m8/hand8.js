'use strict'
// Each example is a single call on the original timeline. No interpolation.
function makeHand({$,opts,cases,tag,phases,samples,openFrame}){
  const eps=cases.filter(c=>c.group==='B'||c.group==='C')
  const byCase=new Map()
  for(const ep of eps){
    const rows=samples.filter(r=>r.episode===ep.ep)
    byCase.set(ep.slug,rows)
  }
  const usable=eps.filter(e=>byCase.get(e.slug).length>0)
  if(!usable.length){$('hand').hidden=true;return ()=>{}}
  const stageKeys=['to_knee','turn','place','spread','to_foot','drape']
  const actions=$('actCase'),mode=$('actMode'),stage=$('actStage'),index=$('actIndex')
  opts(actions,eps.map(c=>[c.slug,tag(c)+(byCase.get(c.slug).length?'':' · 无调用')]))
  opts(stage,['all','uncover',...stageKeys.slice(0,3),'cover',...stageKeys.slice(3)].map(k=>[k,k==='all'?'所有动作':phases[k]]))
  const vec=(r,key)=>['x','y','z'].map(v=>r[key+'_'+v+'_mm'])
  const signed=x=>(x>=.005?'+':'')+(Math.abs(x)<.005?0:x).toFixed(2)
  function axes(id,y,p,q,scale){
    const step=108/scale,pt=a=>[160+a[0]*step,136-a[y]*step]
    const top=y===1?'远侧 +Y':'上方 +Z',bottom=y===1?'近侧':'下方'
    const a=pt(p),b=pt(q),tip=x=>x.join(' ')
    const arrow=(z,c,w,r)=>{
      const dx=z[0]-160,dy=z[1]-136,length=Math.hypot(dx,dy)
      const s=Math.min(8,length*.48),off=Math.atan2(dy,dx)
      const h=(d)=>[z[0]-s*Math.cos(off+d),z[1]-s*Math.sin(off+d)]
      return '<g stroke="'+c+'" stroke-width="'+w+'" fill="none" stroke-linecap="round" stroke-linejoin="round"><path d="M160 136 L'+tip(z)+'"/>'+
       (length>12?'<path d="M'+tip(h(-.55))+' L'+tip(z)+' L'+tip(h(.55))+'"/>':'')+
       '<circle cx="'+z[0]+'" cy="'+z[1]+'" r="'+r+'" fill="'+(r>3?'white':c)+'" stroke-width="2"/></g>'
    }
    $(id).innerHTML='<g text-anchor="middle" fill="#52677d" font-size="12.5">'+
      '<text x="160" y="17">'+top+'</text><text x="160" y="262">'+bottom+'</text>'+
      '<text x="26" y="140">头端</text><text x="294" y="140">脚端</text>'+
      '<text x="24" y="19" font-size="14" fill="#1a3049" font-weight="650">'+(y===1?'XY':'XZ')+'</text>'+
      '<text x="307" y="19" text-anchor="end">±'+scale+' mm</text></g>'+
      '<path d="M52 28h216v216H52Z M106 28v216 M214 28v216 M52 82h216 M52 190h216" fill="none" stroke="#e2e9f1"/>'+
      '<path d="M52 136h216m-5 -3l5 3 -5 3 M160 244v-216m-3 5l3 -5 3 5" fill="none" stroke="#aabacf" stroke-width="1.2"/>'+
      '<circle cx="160" cy="136" r="3.2" fill="#1a3049"/>'+
      arrow(a,'#007766',4.5,4.5)+arrow(b,'#3152db',2.2,2.3)+
      '<path d="M'+tip(a)+' L'+tip(b)+'" stroke-width="2" stroke-dasharray="3 2" stroke="#d65b17" fill="none"/>'
  }
  let current,subset=[],picked
  function worst(){
    if(!subset.length)return
    draw(subset.reduce((best,row,j)=>row.error_mm>subset[best].error_mm?j:best,0))
  }
  function draw(i){
    const r=subset[i]
    if(!r)return
    index.value=i;picked=r
    $('actTime').textContent=phases[r.phase]+'　·　TICK '+r.tick+'　/　'+((r.tick-current.first)/120).toFixed(2)+' s'
    $('actCount').textContent=(i+1)+' / '+subset.length+' 步'
    $('actBack').disabled=i===0;$('actNext').disabled=i===subset.length-1
    const canOpen=current.public||current.data.some(f=>f.tick===r.tick)
    $('actShow').disabled=!canOpen
    const p=vec(r,'true'),q=vec(r,'pred'),d=vec(r,'diff')
    const extent=Math.max(1,...p.map(Math.abs),...q.map(Math.abs))*1.07
    const span=[2,3,5,8,10,12,15,20,25,30,40,50].find(n=>n>=extent)||Math.ceil(extent)
    axes('actXY',1,p,q,span);axes('actXZ',2,p,q,span)
    $('actNorm').textContent='单步偏差　'+r.error_mm.toFixed(3)+' mm'
    $('actAngle').textContent=r.angle_deg==null?'方向角缺测':'方向夹角 '+r.angle_deg.toFixed(2)+'°'
    const row=(label,v,c)=>'<tr><th style="color:'+c+'">'+label+'</th>'+v.map(x=>'<td>'+signed(x)+'</td>').join('')+'</tr>'
    const label=mode.selectedOptions[0].text
    $('actVec').innerHTML='<table><thead><tr><th>位移 · mm</th><th>X</th><th>Y</th><th>Z</th></tr></thead><tbody>'+
      row('真值输入',p,'#007766')+row(label,q,'#3152db')+row('相差',d,'#ac5019')+'</tbody></table>'
    const motion=(a,k)=>{
      const labels=[['朝头端','朝脚端'],['靠近机器人','远离机器人'],['向下','向上']]
      return labels[k][+(a>0)]+' '+Math.abs(a).toFixed(2)+' mm'
    }
    const big=d.map((a,i)=>Math.abs(a)>=.005?motion(a,i):'').filter(Boolean)
    $('actMotion').textContent=big.length?'与原动作相比，'+big.join('，')+'。':'各轴位移差均小于 0.005 mm。'
    $('actRemark').textContent=(canOpen?'可定位到上方回放中的同一帧。':'这一帧只在服务器原视频中。')+
       '序号只包含所选阶段实际记录的调用，跳过未调用区间。任一动作短于 0.5 mm 时不算夹角。'
  }
  function change(tick){
    current=eps.find(c=>c.slug===actions.value)
    const key=stage.value
    subset=byCase.get(current.slug).filter(r=>r.method===mode.value&&(key==='all'||r.phase===key||
     (key==='uncover'&&stageKeys.slice(0,3).includes(r.phase))||(key==='cover'&&stageKeys.slice(3).includes(r.phase))))
    picked=null
    index.max=Math.max(0,subset.length-1)
    $('actContent').hidden=!subset.length
    document.querySelector('.handnav').hidden=!subset.length
    $('actID').textContent=tag(current)
    $('actTime').textContent='该范围没有动作网络调用'
    if(!subset.length)return
    const j=subset.findIndex(r=>r.tick===tick)
    if(j===-1)worst();else draw(j)
  }
  index.oninput=()=>draw(+index.value)
  $('actWorst').onclick=worst
  $('actBack').onclick=()=>draw(+index.value-1)
  $('actNext').onclick=()=>draw(+index.value+1)
  $('actShow').onclick=()=>{if(picked)openFrame(current,picked.tick)}
  actions.onchange=()=>{stage.value='all';change()}
  stage.onchange=()=>change()
  mode.onchange=()=>change(picked?.tick)
  const start=usable.find(c=>c.slug==='ab02-b')||usable[0]
  actions.value=start.slug
  change()
  return (slug,tick)=>{
    if(!byCase.has(slug))return
    if(actions.value!==slug){actions.value=slug;stage.value='all';change(tick);return}
    const j=subset.findIndex(r=>r.tick===tick)
    if(j!==-1)draw(j)
  }
}
