'use strict'
;(()=>{
  const $=id=>document.getElementById(id)
  const D=window.M8DATA,V=window.M8NUMBERS,v=$('movie')
  const show=makeInspector(D)
  const frameIndex=()=>Math.min(item.frames-1,Math.max(0,Math.floor(24*v.currentTime+1e-4)))
  const unit=x=>x==null?'—':x.toFixed(2)+'<small>mm</small>'
  let item,active,position=-1,pending=0,buttons=[],reflectStep=()=>{}
  const tag=c=>c.slug==='demo'?'示范':c.slug.toUpperCase().replace('-',' / ')
  const opts=(select,choices)=>select.replaceChildren(...choices.map(([k,n])=>new Option(n,k)))
  const cases=D.cases
  opts($('case'),cases.map(c=>[c.slug,tag(c)+'　'+c.title]))
  const hot=[]
  cases.filter(c=>c.public).forEach(c=>{
    const b=document.createElement('button')
    b.innerText=c.slug==='demo'?'二次闭合':c.title.includes('回合均值最差')?'最差回合':c.title.split(' · 单帧')[0]
    b.title=tag(c)+'　'+c.title;b.onclick=()=>choose(c.slug)
    $('shortcuts').appendChild(b);hot.push([c.slug,b])
  })
  function trace(){
    const can=$('trace'),d=window.devicePixelRatio||1
    const r=can.getBoundingClientRect(),w=can.width=Math.round(r.width*d),h=can.height=Math.round(r.height*d)
    if(!w||!h)return
    const g=can.getContext('2d')
    const peak=Math.ceil(Math.max(...item.curve.map(z=>z[0]))/5)*5
    $('extent').textContent='0 – '+peak
    function pt(i){return [i*(w-4*d)/(item.frames-1)+2*d,h-4*d-item.curve[i][0]*(h-9*d)/peak]}
    g.strokeStyle='#e1e8f2';g.lineWidth=d
    for(let z of [0,.5,1]){g.beginPath();g.moveTo(0,h-4*d-z*(h-9*d));g.lineTo(w,h-4*d-z*(h-9*d));g.stroke()}
    g.beginPath();item.curve.forEach((row,i)=>g.lineTo(...pt(i)))
    g.strokeStyle='#3159d6';g.lineWidth=1.6*d;g.stroke()
    g.lineTo(w,h);g.lineTo(0,h);g.closePath();g.fillStyle='#3159d612';g.fill()
    const [x,y]=pt(position)
    g.beginPath();g.moveTo(x,0);g.lineTo(x,h);g.lineWidth=1.3*d;g.strokeStyle='#1f3457';g.stroke()
    g.beginPath();g.arc(x,y,3.6*d,0,2*Math.PI);g.fillStyle='#f27132';g.fill()
  }
  function update(i){
    if(i===position||!item.curve[i])return
    position=i
    if(item.public){
      $('slider').value=i
      const time=n=>Math.floor(n/60)+':'+(n%60).toFixed(2).padStart(5,'0')
      $('seconds').textContent=time(i/24)+' / '+time(item.frames/24)
    }
    $('tick').textContent='TICK '+(item.first+i*5)
    $('counter').textContent=(i+1)+' / '+item.frames+' 帧'
    $('mean').innerHTML=unit(item.curve[i][0])
    $('action').innerHTML=unit(item.curve[i][1])
    $('prev').disabled=!i;$('next').disabled=(i>=item.frames-1)
    buttons.forEach(([k,b])=>b.setAttribute('aria-pressed',k===i))
    trace()
  }
  function seek(i){
    i=Math.min(item.frames-1,Math.max(0,i))
    if(item.public){
      v.pause();pending=i
      if(v.readyState){
        // Re-seeking a paused final frame can make Chromium snap its clock to duration.
        // Retain the decoded frame when the requested timestamp has already been reached.
        const target=(i+.04)/24
        if(v.seeking||Math.abs(v.currentTime-target)>1e-5)v.currentTime=target
        pending=null
      }
    }
    update(i)
    const matching=item.data.find(f=>f.index===i)
    if(matching&&matching!==active)setMesh(matching)
    reflectStep(item.slug,item.first+i*5)
  }
  function setMesh(f){
    active=f
    if(item.stills)$('board').src='media/frames/'+item.slug+'-'+f.tick+'.webp'
    $('event').value=f.tick
    show(f)
  }
  function jump(tick) {
    const f=item.data.find(f=>f.tick===+tick)||item.data[0]
    setMesh(f);seek(f.index)
  }
  $('event').onchange=e=>jump(e.target.value)
  function choose(slug,tick){
    v.pause()
    item=cases.find(c=>c.slug===slug)||cases[0]
    $('case').value=item.slug;position=-1
    $('trace').style.cursor=item.public?'crosshair':'default'
    hot.forEach(([k,b])=>b.setAttribute('aria-pressed',k===item.slug))
    $('caseTitle').textContent=item.title
    $('episode').textContent=item.ep
    const isC=item.group==='C'
    const info=!item.different?'教师轨迹只展示几何误差。该回合属于训练集。':
      'M7 '+(item.passed?'通过':'未通过')+'。'+(item.group==='A'?'规则轨迹无动作网络输出。':isC?'比较 MPPI 加权前的网络输出。':'直接比较动作网络输出。')
    $('meaning').textContent=info
    const base='media/'+item.slug
    v.hidden=!item.public
    $('fallback').hidden=item.public||item.stills
    $('stills').hidden=$('board').hidden=!item.stills
    $('slider').max=item.frames-1
    $('play').textContent='播放'
    $('transport').hidden=!item.public
    $('dual').hidden=!item.public
    $('dualLink').hidden=!item.public
    if(item.public){
      $('fullMovie').href=v.src=base+'.mp4'
      $('still').href=v.poster=base+'-'+item.focus+'.jpg'
      $('pairOpen').href=$('pairImage').src=base+'-pair.jpg'
      $('dualLink').textContent='双相机视野　·　TICK '+item.pair+' ↓'
      v.load()
    }else{v.removeAttribute('src');v.removeAttribute('poster');v.load()}
    buttons=[]
    $('moments').replaceChildren()
    for(const f of item.data){
      const b=document.createElement('button')
      b.textContent=f.title
      b.title='TICK '+f.tick+' / '+f.name
      b.onclick=()=>jump(f.tick)
      $('moments').appendChild(b);buttons.push([f.index,b])
    }
    opts($('event'),item.data.map(f=>[f.tick,'TICK '+f.tick+'　'+f.title]))
    jump(tick||item.focus)
  }
  $('case').onchange=e=>choose(e.target.value)
  $('prev').onclick=()=>seek(position-1)
  $('next').onclick=()=>seek(position+1)
  const toggle=()=>{if(item.public){if(v.paused)v.play();else v.pause()}}
  $('fromZero').onclick=()=>{seek(0);v.play()}
  $('play').onclick=v.onclick=toggle
  $('slider').oninput=e=>seek(+e.target.value)
  v.onplay=()=>{$('play').textContent='暂停'}
  v.onkeydown=e=>{if(e.key===' '||e.key==='Enter'){e.preventDefault();toggle()}}
  $('expand').onclick=()=>{
    const container=v.closest('.media')
    if(document.fullscreenElement)document.exitFullscreen()
    else if(container.requestFullscreen)container.requestFullscreen()
    else if(v.webkitEnterFullscreen)v.webkitEnterFullscreen()
    else window.open(v.src,'_blank','noopener')
  }
  document.addEventListener('fullscreenchange',()=>{$('expand').textContent=document.fullscreenElement?'退出全屏':'全屏'})
  $('speed').onchange=e=>{v.playbackRate=+e.target.value}
  v.onloadedmetadata=()=>{
    if(!item.public)return
    if(pending!=null){v.currentTime=(pending+.04)/24;pending=null}
    v.playbackRate=+$('speed').value
  }
  const sync=()=>{if(item.public&&v.readyState&&pending===null&&!v.seeking)update(frameIndex())}
  v.onseeked=sync
  v.ontimeupdate=sync
  v.onpause=v.onended=()=>{sync();$('play').textContent='播放';if(item.public&&!v.seeking)reflectStep(item.slug,item.first+position*5)}
  if(v.requestVideoFrameCallback){
    const loop=(_,meta)=>{
      if(item.public&&!v.seeking&&!v.paused&&pending===null)update(Math.round(meta.mediaTime*24))
      v.requestVideoFrameCallback(loop)
    }
    v.requestVideoFrameCallback(loop)
  }
  $('trace').onclick=e=>{
    if(!item.public)return
    const r=e.currentTarget.getBoundingClientRect()
    seek(Math.round((e.clientX-r.left)/r.width*(item.frames-1)))
  }
  window.addEventListener('resize',trace)
  window.addEventListener('keydown',e=>{
    if(!item.public||['INPUT','SELECT','VIDEO'].includes(e.target.tagName)||e.ctrlKey||e.altKey||e.metaKey)return
    if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();seek(position+(e.key==='ArrowLeft'?-1:1))}
  })
  const query=new URLSearchParams(location.search)
  choose(query.get('case'),Number(query.get('tick')))
  const stages={all:'全程',approach:'初始与接近',uncover:'掀开',settle1:'掀开后撤手与落稳',regrasp:'重抓',cover:'盖回',settle2:'盖回后撤手与落稳',close1:'首次闭合',close2:'二次闭合'}
  opts($('stage'),Object.entries(stages))
  const parts={all:'全被面',policy64:'策略 64 点',near:'近侧边',foot:'脚端边',far:'远侧边',head:'头端边',
     grasp1:'第一次抓取邻域',grasp2:'第二次抓取邻域',visible:'顶视可见',occluded:'顶视遮挡',self_hidden:'被子自遮挡',
     robot_hidden:'机器人遮挡',scene_hidden:'场景遮挡',out_of_view:'视野外',rescued:'仅头部可见',neither:'两者均不可见'}
  const phases={uncover:'掀开',to_knee:'向膝拉',turn:'转向',place:'放下被角',cover:'盖回',spread:'铺展',to_foot:'拉向脚端',drape:'垂下被边',all:'动作合计'}
  reflectStep=makeHand({$,opts,cases,tag,phases,samples:V.action_steps,openFrame:(c,t)=>{
    if(c!==item)choose(c.slug)
    seek((t-c.first)/5)
    $('replay').scrollIntoView()
  }})
  reflectStep(item.slug,item.first+position*5)
  const zones={right_calf:'右小腿',other_calf:'另一小腿',right_thigh:'右大腿',left_thigh:'左大腿',trunk:'躯干',max_exposure:'四区最大误露'}
  const fmt=x=>x==null||x===''?'—':Number(x).toFixed(2)
  const pct=x=>x==null||x===''?'—':fmt(x)+'%'
  const frac=(a,b)=>b?a+' / '+b:'—'
  const num=x=>x==null?'—':Number(x).toLocaleString('zh-CN')
  const vector=r=>r?.n?['x','y','z'].map(a=>r['delta_'+a]).map(v=>(v>0?'+':'')+fmt(v)).join('　'):'—'
  function table(target,head,rows,hi=-1){
    const html='<table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+
      rows.map(r=>'<tr>'+r.map((v,j)=>'<td'+(j===hi?' class="hi"':'')+'>'+(v??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
    $(target).innerHTML=html
  }
  function result(){
    const g=$('group').value,stage=$('stage').value
    const find=(key,selector)=>V[key].find(r=>r.group===g&&Object.keys(selector).every(k=>r[k]===selector[k]))||{}
    const by=(key,selector,method='rgb')=>find(key,{method,...selector})
    table('geometry',['区域','回合','帧','材料点时刻','固定均值','打乱均值','单图均值','中位数','P95'],
      Object.entries(parts).map(([part,name])=>{
        const sel={part,period:stage},r=by('geometry',sel)
        return [name,num(r.episodes),num(r.frames),num(r.n),fmt(by('geometry',sel,'mean').mean),
          fmt(by('geometry',sel,'shuffle').mean),fmt(r.mean),fmt(r.median),fmt(r.p95)]
      }),6)
    table('actions',['动作','有输出回合 / 总数','步数','固定均值','打乱均值','单图均值','P95','最大','平均位移差　X / Y / Z'],
      Object.entries(phases).map(([s,name])=>{
        const r=by('actions',{stage:s})
        return [name,frac(r.episodes,r.attempted),num(r.n),fmt(by('actions',{stage:s},'mean').mean),fmt(by('actions',{stage:s},'shuffle').mean),
          fmt(r.mean),fmt(r.p95),fmt(r.max),vector(r)]
      }),5)
    const scan=by('scan',{})
    const fields=[['右小腿覆盖误差',fmt(by('coverage',{metric:'calf'}).mean)],
       ['四区最大误露误差',fmt(by('coverage',{metric:'max_exposure'}).mean)],
       ['找到候选 / 已重扫',frac(scan.pred_found,scan.n)],
       ['候选定位均值',scan.pred_found?fmt(scan.location_mm)+' mm':'—']]
    $('operations').innerHTML=fields.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('')
    const t=[]
    for(const state of ['S1','S2'])for(const [region,name] of Object.entries(zones)){
      const z=by('threshold',{state,region})
      t.push([state+'　'+name,fmt(z.mean),frac(z.flip,z.n),z.false_pass,z.false_fail,z.missing,z.undefined])
    }
    table('threshold',['状态与区域','平均绝对误差','判反 / 有效','误判通过','误判失败','未到达','未定义'],t,2)
    table('rescue',['区域 · 全程','顶视不可见','仅头部可见','均不可见','等权比例','合并比例'],
      ['all','border','near','foot','grasp1','grasp2'].map(part=>{
        const r=find('visibility',{part,period:'all'})
        return [parts[part]||'四边并集',num(r.n),num(r.rescued),num(r.neither),pct(r.ratio),pct(r.pooled_ratio)]
      }),4)
  }
  $('reportTitle').textContent=V.trial?'验证集预演':'六个配对初态'
  if(V.trial)$('group').value='all'
  $('group').onchange=result;$('stage').onchange=result
  result()
  const links={'../README.md':'完整报告','../METHODS.md':'实验方法','learning.csv':'训练曲线 CSV','comparison/geometry.csv':'几何误差',
    'comparison/action_steps.csv':'逐步动作','comparison/scan_episodes.csv':'重抓候选','comparison/threshold_cases.csv':'逐回合判断',
    'comparison/visibility.csv':'可见性','figures/contacts.jpg':'全部二次闭合','figures/decisions.png':'右小腿阈值判反','figures/heights.csv':'被面高度','figures/actions.png':'动作对照图','standalone/blanket.obj':'独立推理网格','standalone/overlay.png':'独立推理叠图'}
  for(const [src,title] of Object.entries(links)){
    const a=document.createElement('a')
    a.href=src;a.textContent=title+' ↗';$('links').appendChild(a)
  }
})()
