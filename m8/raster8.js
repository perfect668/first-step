// Offline orthographic rasterizer. Same camera and original triangle indices
// on both panels. The depth test resolves folds, independent of triangle order.
function makeInspector(source) {
  const el=id=>document.getElementById(id)
  const unpack=(b64,T)=>new T(Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer)
  const faces=unpack(source.faces,Uint16Array), N=1891
  const heatTable=[[0,32,46,92],[2,43,110,174],[5,49,176,178],[10,161,212,149],
                   [20,252,214,96],[50,246,129,61],[100,180,37,60]]
  const where=['可见','被子自遮挡','机器人遮挡','场景遮挡','视野外','边界']
  const blend=(x,y,a)=>x+(y-x)*a
  function colour(t) {
    t=Math.min(100,Math.max(t,0))
    let j=1
    while (t>heatTable[j][0]) j++
    const l=heatTable[j-1],h=heatTable[j],a=(t-l[0])/(h[0]-l[0])
    return [1,2,3].map(k=>blend(l[k],h[k],a))
  }
  const q=el('q'),x=el('x'),heat=el('heat')
  let az=.28, tilt=.40, zoom=1, point=0, key, tags, geom, errors, colours, pending, drag
  const clamp=(a,b,t)=>Math.min(b,Math.max(a,t))
  const ctx=c=>c.getContext('2d',{willReadFrequently:true})
  const byCamera=new Map()
  function setup(canvas,cheap=false) {
    const rect=canvas.getBoundingClientRect()
    const dpr=cheap?.9:clamp(1.5,2,window.devicePixelRatio||1)
    const w=Math.min(1728,Math.round(dpr*rect.width))
    const h=Math.round(w*rect.height/rect.width)
    if (!w||!h) return null
    canvas.width=w
    canvas.height=h
    return {w,h,g:ctx(canvas),d:w/rect.width}
  }
  function circle(g,u,v,r,col,line='#132841',lw=1.5) {
    g.beginPath();g.arc(u,v,r,0,2*Math.PI)
    g.fillStyle=col;g.fill();g.lineWidth=lw;g.strokeStyle=line;g.stroke()
  }
  function render(canvas,idx) {
    const info=setup(canvas,!!drag)
    if(!info)return
    const {g,w,h,d}=info
    const v=geom[idx]
    const ca=Math.cos(az),sa=Math.sin(az),ct=Math.cos(tilt),st=Math.sin(tilt)
    const factor=Math.min(w/2.21,h/(1.20+.18*Math.abs(st)))*zoom
    const focus=tilt>=0?.90:.85,cy=tilt>=0?.45:.50
    function project(a,b,c) {
      const z=c-focus,s=(a-.06)*sa+b*ca
      return [w*.5+(-(a-.06)*ca+b*sa)*factor,h*cy-(z*ct-s*st)*factor,s*ct+z*st]
    }
    g.fillStyle='#f7f9fc';g.fillRect(0,0,w,h)
    g.strokeStyle='#dce4ec';g.lineWidth=d*.73
    function grid(a,b) {
      const u=project(...a),v=project(...b)
      g.beginPath();g.moveTo(u[0],u[1]);g.lineTo(v[0],v[1]);g.stroke()
    }
    for(let k=0;k<=10;k++)grid([-.95+k*.2,-.50,.765],[-.95+k*.2,.50,.765])
    for(let k=0;k<=5;k++)grid([-.95,-.5+k*.2,.765],[1.05,-.5+k*.2,.765])
    const pos=new Float32Array(N*3),normals=new Float32Array(N*3)
    for(let j=0;j<N*3;j+=3)pos.set(project(v[j],v[j+1],v[j+2]),j)
    for(let f=0;f<faces.length;f+=3) {
      const a=faces[f]*3,b=faces[f+1]*3,c=faces[f+2]*3
      const i=v[b]-v[a],j=v[b+1]-v[a+1],k=v[b+2]-v[a+2]
      const l=v[c]-v[a],m=v[c+1]-v[a+1],n=v[c+2]-v[a+2]
      const nx=j*n-k*m,ny=k*l-i*n,nz=i*m-j*l
      for(const r of [a,b,c]){normals[r]+=nx;normals[r+1]+=ny;normals[r+2]+=nz}
    }
    const shade=new Float32Array(N),fill=idx?[95,127,230]:[44,173,152]
    for(let j=0;j<N;j++) {
      const a=normals[j*3],b=normals[j*3+1],c=normals[j*3+2],n=Math.hypot(a,b,c)||1
      shade[j]=.46+.4*Math.abs((-.37*a+.3*b+.87*c)/n)+.14*Math.abs((sa*ct*a+ca*ct*b+st*c)/n)
    }
    const zbuf=new Float32Array(w*h).fill(-100),ids=new Int16Array(w*h).fill(-1)
    const img=g.getImageData(0,0,w,h),pixels=img.data
    const showHeat=idx===1&&el('error').checked
    const step=.03*factor, pen=d*.72
    for(let f=0;f<faces.length;f+=3) {
      const A=faces[f],B=faces[f+1],C=faces[f+2],a=A*3,b=B*3,c=C*3
      const u=pos[a],t=pos[a+1],p=pos[b],r=pos[b+1],m=pos[c],n=pos[c+1]
      const l=Math.max(0,Math.floor(Math.min(u,p,m))),right=Math.min(w-1,Math.ceil(Math.max(u,p,m)))
      const top=Math.max(0,Math.floor(Math.min(t,r,n))),bottom=Math.min(h-1,Math.ceil(Math.max(t,r,n)))
      const bx=p-u,by=r-t,cx=m-u,cy=n-t,det=bx*cy-by*cx
      if(Math.abs(det)<1.e-7)continue
      const ai=(A/31)|0,bi=(B/31)|0,ci=(C/31)|0,aj=A%31,bj=B%31,cj=C%31
      for(let y=top;y<=bottom;y++){
        for(let px=l;px<=right;px++){
          const e=((px-u)*cy-(y-t)*cx)/det,vv=((y-t)*bx-(px-u)*by)/det,a1=1-e-vv
          if(a1<-.000001||e<-.000001||vv<-.000001) continue
          const dst=y*w+px,z=pos[a+2]*a1+pos[b+2]*e+pos[c+2]*vv
          if(z<zbuf[dst])continue
          zbuf[dst]=z;ids[dst]=a1>=e&&a1>=vv?A:e>=vv?B:C
          const light=a1*shade[A]+e*shade[B]+vv*shade[C]
          const U=ai*a1+bi*e+ci*vv,V=aj*a1+bj*e+cj*vv
          const dist=Math.min(Math.abs(U-Math.round(U)),Math.abs(V-Math.round(V)))*step
          const edge=Math.min(U,V,60-U,30-V)*step
          const line=Math.max(0,1-dist/pen)*(showHeat?.14:.56)
          const shadow=edge<pen?.58:1
          for(let k=0;k<3;k++){
            const colour=showHeat?(a1*colours[a+k]+e*colours[b+k]+vv*colours[c+k])*(.75+.25*light):fill[k]*light+12
            pixels[4*dst+k]=blend(colour,243,line)*shadow
          }
        }
      }
    }
    g.putImageData(img,0,0)
    if(el('ids').checked) for(const i of source.ids)circle(g,pos[i*3],pos[i*3+1],2.25*d,'#fef9e8','#213751',.9*d)
    const u=pos[3*point],v0=pos[3*point+1]
    circle(g,u,v0,6.1*d,'#ffffff','#15253c',1.85*d)
    circle(g,u,v0,2.7*d,'#e45124','#fff',.25*d)
    g.fillStyle='#354a63';g.fillRect(17*d,h-16*d,.2*factor,1.8*d)
    g.font=(12*d)+'px sans-serif';g.fillText('20 cm',25*d+.2*factor,h-12*d)
    byCamera.set(canvas,ids)
  }
  function map(){
    const info=setup(heat)
    if(!info)return
    const {w,h,d,g}=info
    const small=document.createElement('canvas')
    small.width=61;small.height=31
    const s=small.getContext('2d'),image=s.createImageData(61,31)
    for(let i=0;i<N;i++){
      const j=4*((i%31)*61+60-Math.floor(i/31))
      image.data.set([colours[i*3],colours[i*3+1],colours[i*3+2],255],j)
    }
    s.putImageData(image,0,0)
    g.imageSmoothingEnabled=true;g.drawImage(small,0,0,w,h)
    const u=w*(60.5-Math.floor(point/31))/61,v=h*(.5+point%31)/31
    g.strokeStyle='#fff9';g.lineWidth=d;g.beginPath()
    g.moveTo(u,0);g.lineTo(u,h);g.moveTo(0,v);g.lineTo(w,v);g.stroke()
    circle(g,u,v,d*5.5,'#ffffffaa','#16273f',d*2)
  }
  function schedule() {
    if(pending||!key)return
    pending=requestAnimationFrame(()=>{
      pending=0;render(q,0);render(x,1);map()
    })
  }
  function focus(id) {
    point=clamp(0,N-1,Math.round(id)||0)
    el('pointID').value=point
    const arr=geom.map(v=>Array.from(v.slice(point*3,point*3+3)).map(x=>x*1000))
    arr.push(arr[1].map((x,i)=>x-arr[0][i]))
    let html='<table><thead><tr><th>床坐标</th><th>X</th><th>Y</th><th>Z</th></tr></thead><tbody>'
    for(let i=0;i<3;i++)html+='<tr><td>'+['真值','预测','差值'][i]+'</td>'+arr[i].map(v=>'<td>'+v.toFixed(2)+'</td>').join('')+'</tr>'
    el('pos').innerHTML=html+'</tbody></table>'
    el('visible').textContent='顶视 '+where[tags[point]]+'　/　头部 '+where[tags[N+point]]
    el('pointError').textContent=errors[point].toFixed(2)+' mm'
    schedule()
  }
  for(const canvas of [q,x]){
    canvas.onpointerdown=e=>{
      if(e.button!==0)return
      canvas.setPointerCapture(e.pointerId)
      drag={x:e.clientX,y:e.clientY,a:az,e:tilt}
    }
    canvas.onpointermove=e=>{
      if(!drag)return
      az=drag.a+(e.clientX-drag.x)*.009
      tilt=clamp(-1.54,Math.PI/2,drag.e+(e.clientY-drag.y)*.009)
      schedule()
    }
    canvas.onpointercancel=()=>{drag=null;schedule()}
    canvas.onpointerup=e=>{
      if(!drag)return
      const t=drag;drag=null
      if(Math.hypot(t.x-e.clientX,t.y-e.clientY)<5){
        const b=canvas.getBoundingClientRect(),a=byCamera.get(canvas)
        const ix=Math.floor((e.clientX-b.left)*canvas.width/b.width)
        const iy=Math.floor((e.clientY-b.top)*canvas.height/b.height)
        if(a&&a[iy*canvas.width+ix]>=0)focus(a[iy*canvas.width+ix])
      }
      schedule()
    }
  }
  heat.onpointerdown=e=>{
    const b=heat.getBoundingClientRect()
    const x=clamp(0,60,Math.floor((e.clientX-b.left)/b.width*61))
    const y=clamp(0,30,Math.floor((e.clientY-b.top)/b.height*31))
    focus((60-x)*31+y)
  }
  el('pointID').onchange=e=>focus(+e.target.value)
  el('largest').onclick=()=>focus(key.maximum)
  el('binding').onclick=()=>focus(key.mark[0])
  el('ids').onchange=schedule
  el('error').onchange=e=>{el('viewLabel').textContent=e.target.checked?'预测 · 误差着色':'单帧预测';schedule()}
  el('zoom').oninput=e=>{zoom=+e.target.value/100;schedule()}
  for(const [name,a,t] of [['reset',.28,.4],['top',0,Math.PI/2],['side',0,.04],['end',Math.PI/2,.2]]){
    el(name).onclick=()=>{az=a;tilt=t;zoom=1;el('zoom').value=100;schedule()}
  }
  window.addEventListener('resize',schedule)
  return frame=>{
    key=frame;tags=unpack(frame.tags,Uint8Array)
    const v=unpack(frame.vertices,Float32Array)
    geom=[v.subarray(0,3*N),v.subarray(3*N)]
    errors=new Float32Array(N);colours=new Float32Array(3*N)
    for(let i=0;i<N;i++){
      const a=i*3,b=a+N*3
      errors[i]=1000*Math.hypot(v[b]-v[a],v[b+1]-v[a+1],v[b+2]-v[a+2])
      colours.set(colour(errors[i]),a)
    }
    el('binding').disabled=!frame.mark.length
    const status=frame.status||frame.name
    el('meshTime').textContent='TICK '+frame.tick+'　/　'+status+'　/　均值 '+frame.full[0].toFixed(2)+' mm'
    focus(frame.mark[0]??frame.maximum)
  }
}
