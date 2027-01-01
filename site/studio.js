import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js'
import {rangefinder} from './camera.js'
import matched from '../evidence/bundle_trial.json'
import focal from '../evidence/focal_trial.json'
import report from '../evidence/sparse_surface_t4.json'
import controls from '../evidence/joint_trial.json'
import finalTrial from '../evidence/finish_trial.json'
import {initStudy} from './results.js'
import staged from '../evidence/staged_trial.json'

const $=id=>document.getElementById(id), notice=t=>$('notice').textContent=t
const tabs=['studio','results','setup']
function navigate(){
  const id=tabs.includes(location.hash.slice(1))?location.hash.slice(1):'studio'
  for(const name of tabs){
    $(name).hidden=name!==id
    const link=document.querySelector('nav a[href="#'+name+'"]')
    if(name===id)link.setAttribute('aria-current','page')
    else link.removeAttribute('aria-current')
  }
  scrollTo(0,0)
}
onhashchange=navigate;navigate()
let stats,names
function chooseLegacy(){
  const key=$('trial').value, previous=key==='previous'
  const bundle=key.startsWith('match-')
  const experiment=bundle?matched[key.slice(6)].metrics:previous?report.reserved:focal[key].metrics
  const methods=bundle?['control','bundle','optimized','detail']:previous?['baseline','surface','resampled','split','regularized']:['baseline','estimated','exif','carved','clean']
  stats=methods.map(m=>experiment[m])
  names=bundle?['Depth carving','Bundle adjustment','Optimized depth','Detail refit']:previous?['Baseline','Surface','Depth resampling','Selective split','Regularized surface']:
    ['Baseline','Estimated focal length','Photo metadata','Metadata + depth carving','Depth carving + cleanup']
  $('scope').textContent=(key.endsWith('flower')?'Five photos of a flower paperweight. ':'Four photos of a box. ')+
    'Compare eight reserved views from the same object. These development trials measure the real pipeline, separately from the studio simulation.'
  $('paper').href='https://github.com/HasnatKhan010/veriview3d/blob/main/'+(bundle?'BUNDLE_TRIAL':previous?'SPARSE_SURFACE':'FOCAL_TRIAL')+'.md'
}
function choose(){
  const key=$('trial').value, joint=key.startsWith('joint-')
  const edge=$('metric').querySelector('[value="edge_f1"]')
  const latest=key.startsWith('final-')
  edge.disabled=edge.hidden=!(joint||latest)
  if(!joint && !latest && $('metric').value==='edge_f1')$('metric').value='silhouette_iou'
  if(latest){
    const id=key.slice(6)
    const study=finalTrial[id]
    stats=['previous','protected_legs','protected_ridge'].map(k=>study[k].metrics)
    names=['Previous fit','Protected + strokes','Protected + ridge']
    const note={
      rhino:'Only one input clearly showed all four feet. The protected fit kept every sample and improved coverage in all four input masks. Some feet still overlap.',
      flower:'Both protected presets kept the original shape. The ridge pass brings out dark lettering, but it can also emphasize misplaced strokes.',
      box:'The solver found no separated legs and skipped the adjustment. More texture contrast reduced foreground color accuracy.'
    }
    $('scope').textContent=note[id]
    $('paper').href='https://github.com/HasnatKhan010/veriview3d/blob/main/PROTECTED_DETAIL.md'
  }else if(joint){
    const id=key.slice(6)
    const base=controls[id]
    const frames=[base.guided,base.camera,base.joint,staged[id].balanced]
    stats=frames.map(entry=>entry.metrics)
    names=['Guided texture','Camera only','Joint from start','Staged joint fit']
    const object={box:'Lock box · 4 photos',flower:'Flower paperweight · 5 photos',rhino:'Rhino · 4 photos'}[id]
    $('scope').textContent=object+'. Compare the same eight reserved views. The staged fit adjusts cameras first, then the surface. These three development objects still show blur and distortion.'
    $('paper').href='https://github.com/HasnatKhan010/veriview3d/blob/main/JOINT_GEOMETRY.md'
  }else chooseLegacy()
  $('frame').replaceChildren(new Option('Average of eight views',-1))
  for(const [i,row] of stats[0].per_view.entries())$('frame').add(new Option('Frame '+Number(row.image.slice(2,5)),i))
  results()
}
function results(){
  const m=$('metric').value,idx=+$('frame').value
  const values=stats.map(r=>(idx<0?r.mean:r.per_view[idx])[m])
  const max=Math.max(...values),best=m==='gradient_mae'?Math.min(...values):max
  $('bars').replaceChildren()
  values.forEach((value,i)=>{
    const row=document.createElement('div');row.className=value===best?'row best':'row'
    const unit=m==='foreground_psnr_db'?' dB':''
    const cap=['ssim','silhouette_iou','edge_f1'].includes(m)?1:max
    row.innerHTML=names[i]+'<strong>'+value.toFixed(unit?2:4)+unit+'</strong><i><em style="width:'+value/cap*100+'%"></em></i>'
    $('bars').append(row)
  })
  $('finding').textContent=({edge_f1:'Higher scores mean more edges match nearby edges in the photo. Repeated textures can inflate this score.',silhouette_iou:'Higher overlap means a closer outline. Filled gaps can still hide behind a high score.',gradient_mae:'Lower error means edges match the photograph more closely. Noise and misplaced edges both increase error.',ssim:'Higher scores indicate more similar image structure. The background also contributes.',foreground_psnr_db:'Higher values mean closer color agreement inside the object mask.'})[m]
}
$('frame').onchange=$('metric').onchange=results
$('trial').onchange=choose;choose()
initStudy(id=>{
  $('trial').value='final-'+id
  choose()
})
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('cmd').textContent);$('copy').textContent='Copied'}
  catch{getSelection().selectAllChildren($('cmd'));$('copy').textContent='Selected for copying'}
  setTimeout(()=>$('copy').textContent='Copy commands',2000)
}
function studio(){
  const canvas=$('model'),stage=canvas.parentElement
  const renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(devicePixelRatio,2))
  const scene=new T.Scene(),cam=new T.PerspectiveCamera(31,1,.1,100)
  const pm=new T.PMREMGenerator(renderer)
  scene.environment=pm.fromScene(new RoomEnvironment(),.04).texture;pm.dispose()
  scene.environmentIntensity=1.22
  const sun=new T.DirectionalLight(0xfff7eb,2.3);sun.position.set(4,7,3);scene.add(sun)
  const fill=new T.DirectionalLight(0xe0edff,1.2);fill.position.set(-5,3,-2);scene.add(fill)
  const model=rangefinder()
  scene.add(model)
  const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=256
  const ctx=shadowCanvas.getContext('2d'),shade=ctx.createRadialGradient(128,128,0,128,128,127)
  shade.addColorStop(0,'#19100955');shade.addColorStop(.6,'#1910091f');shade.addColorStop(1,'#19100900')
  ctx.fillStyle=shade;ctx.fillRect(0,0,256,256)
  const shadow=new T.Mesh(new T.PlaneGeometry(7,4.7),new T.MeshBasicMaterial({map:new T.CanvasTexture(shadowCanvas),transparent:true,depthWrite:false}))
  shadow.rotation.x=-Math.PI/2;shadow.position.set(0,-1.32,.3);scene.add(shadow)
  const controls=new OrbitControls(cam,canvas)
  controls.enablePan=false;controls.minDistance=5;controls.maxDistance=24
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches
  let auto=!reduced,count=5,cloud,local,views=[],target,mode='solid',phase=0,dirty=true
  function play(v){
    auto=v
    $('play').innerHTML='<svg viewBox="0 0 24 24"><path d="'+(v?'M8 5v14M16 5v14':'M6 4v16l13-8Z')+'"/></svg>'
    $('play').title=v?'Pause rotation':'Rotate model';$('play').setAttribute('aria-label',$('play').title)
  }
  play(auto)
  function go(direction,animate=true){
    const dist=Math.max(stage.clientWidth<500?9.85:9,10/cam.aspect)
    target=direction.clone().normalize().multiplyScalar(dist)
    if(!animate||reduced){cam.position.copy(target);target=null;controls.update()}
    dirty=true
  }
  function reset(animate=true){
    go(new T.Vector3(-.56,.35,1),animate);phase=0;select(-1)
  }
  function resize(){
    if(!stage.clientWidth)return
    const w=stage.clientWidth,h=stage.clientHeight
    renderer.setSize(w,h,false);cam.aspect=w/h;cam.updateProjectionMatrix()
    controls.target.y=-.12
    reset(false)
  }
  new ResizeObserver(resize).observe(stage)
  cam.position.set(-5,3,8);resize()
  function select(i){[...$('shots').children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)))}
  function stop(){play(false);target=null;select(-1)}
  controls.addEventListener('start',stop)
  controls.addEventListener('change',()=>dirty=true)
  $('play').onclick=()=>{play(!auto);select(-1)}
  $('reset').onclick=()=>{stop();reset()}
  $('full').onclick=()=>{
    const on=stage.classList.toggle('expanded')
    $('full').setAttribute('aria-label',$('full').title=on?'Exit expanded view':'Expand viewer')
  }
  addEventListener('keydown',e=>{if(e.key==='Escape'&&stage.classList.contains('expanded'))$('full').click()})
  canvas.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key))return
    e.preventDefault();stop()
    const s=new T.Spherical().setFromVector3(cam.position)
    s.theta+=e.key==='ArrowLeft'?-.16:e.key==='ArrowRight'?.16:0
    s.phi+=e.key==='ArrowUp'?-.12:e.key==='ArrowDown'?.12:0
    s.radius*=e.key==='-'?1.1:['+','='].includes(e.key)?.9:1
    cam.position.setFromSpherical(s.makeSafe());controls.update()
  }
  const clock=new T.Clock()
  renderer.setAnimationLoop(()=>{
    const dt=Math.min(.05,clock.getDelta())
    if($('studio').hidden)return
    if(target){
      const r=T.MathUtils.lerp(cam.position.length(),target.length(),1-Math.exp(-dt*8))
      const q=new T.Quaternion().setFromUnitVectors(cam.position.clone().normalize(),target.clone().normalize())
      cam.position.applyQuaternion(new T.Quaternion().slerp(q,1-Math.exp(-dt*8))).setLength(r)
      if(cam.position.distanceTo(target)<.012){cam.position.copy(target);target=null}
      controls.update()
    }else if(auto){
      const delta=.36*(Math.sin(phase+dt*.47)-Math.sin(phase))
      cam.position.applyAxisAngle(new T.Vector3(0,1,0),delta);phase+=dt*.47;controls.update()
    }
    if(dirty){renderer.render(scene,cam);dirty=false}
  })
  const size=224,rt=new T.WebGLRenderTarget(size,size)
  const depth=new T.MeshDepthMaterial({depthPacking:T.RGBADepthPacking})
  function capture(){
    shadow.visible=false;model.visible=true
    if(cloud)cloud.visible=false
    if(local)local.visible=false
    views=[];$('shots').replaceChildren()
    renderer.setRenderTarget(rt)
    for(let j=0;j<count;j++){
      const a=2*Math.PI*j/count-.48
      const eye=new T.OrthographicCamera(-2.96,2.96,2.96,-2.96,.1,20)
      eye.position.set(Math.sin(a),j%2===0?.36:-.12,Math.cos(a)).normalize().multiplyScalar(10)
      eye.lookAt(0,0,.18)
      const pixels=new Uint8Array(size*size*4),z=new Uint8Array(pixels.length)
      renderer.setClearColor(0,0);renderer.render(scene,eye)
      renderer.readRenderTargetPixels(rt,0,0,size,size,pixels)
      scene.overrideMaterial=depth;renderer.render(scene,eye)
      renderer.readRenderTargetPixels(rt,0,0,size,size,z);scene.overrideMaterial=null
      views.push({eye,pixels,z})
      const b=document.createElement('button'),pic=document.createElement('canvas')
      b.setAttribute('aria-label','Orbit to capture '+(j+1));pic.width=size;pic.height=164
      const pen=pic.getContext('2d'),frame=pen.createImageData(size,size)
      for(let y=0;y<size;y++)frame.data.set(pixels.subarray(y*size*4,(y+1)*size*4),(size-1-y)*size*4)
      for(let i=0;i<frame.data.length;i++)if(i%4!==3)frame.data[i]=255*Math.pow(frame.data[i]/255,1/2.2)
      pen.putImageData(frame,0,-30);b.append(pic)
      const label=document.createElement('b');label.textContent=j+1;b.append(label)
      b.onclick=()=>{if(mode==='local')show('solid');stop();go(eye.position);select(j)}
      $('shots').append(b)
    }
    renderer.setRenderTarget(null)
    dispose(cloud);cloud=null;show('solid');select(-1)
    $('build').disabled=false
  }
  function dispose(obj){if(obj){scene.remove(obj);obj.geometry.dispose();obj.material.dispose()}}
  function points(pos,col,radius){
    const geo=new T.BufferGeometry()
    geo.setAttribute('position',new T.Float32BufferAttribute(pos,3))
    geo.setAttribute('color',new T.Float32BufferAttribute(col,3))
    const result=new T.Points(geo,new T.PointsMaterial({size:radius,vertexColors:true}))
    scene.add(result);return result
  }
  function reconstruct(){
    const xyz=[],colors=[],point=new T.Vector3()
    for(const {eye,pixels,z} of views){
      for(let i=0;i<z.length;i+=4){
        if(!pixels[i+3])continue
        const d=z[i]/256+z[i+1]/65536+z[i+2]/16777216+z[i+3]/4278190080
        point.set(((i/4)%size+.5)*2/size-1,(Math.floor(i/4/size)+.5)*2/size-1,d*2-1).unproject(eye)
        xyz.push(point.x,point.y,point.z)
        colors.push(pixels[i]/255,pixels[i+1]/255,pixels[i+2]/255)
      }
    }
    return points(xyz,colors,.049)
  }
  function show(next){
    mode=next
    if(next==='points'&&!cloud)cloud=reconstruct()
    if(cloud)cloud.visible=next==='points'
    if(local)local.visible=next==='local'
    model.visible=next==='solid';shadow.visible=next!=='local'
    $('solid').setAttribute('aria-pressed',String(model.visible))
    $('points').setAttribute('aria-pressed',String(next==='points'))
    $('build').textContent=next==='solid'?'Build point cloud':'Show model'
    notice(next==='solid'?'Interactive simulation with synthetic depth':next==='points'?cloud.geometry.attributes.position.count.toLocaleString()+' points from '+count+' synthetic views':'Local preview · '+local.geometry.attributes.position.count.toLocaleString()+' splat centers')
    dirty=true
  }
  $('solid').onclick=()=>show('solid');$('points').onclick=()=>show('points')
  $('build').onclick=()=>show(mode==='solid'?'points':'solid')
  for(const b of document.querySelectorAll('[data-count]'))b.onclick=()=>{
    count=Number(b.dataset.count)
    for(const el of document.querySelectorAll('[data-count]'))el.setAttribute('aria-pressed',String(el===b))
    capture();show('points')
  }
  $('open').onclick=()=>$('file').click()
  $('file').onchange=async e=>{
    const f=e.target.files[0];if(!f)return
    e.target.value=''
    try{
      if(!f.size||f.size%32||f.size>64*1024*1024)throw Error('Choose a 32-byte .splat file up to 64 MB.')
      const data=new DataView(await f.arrayBuffer()),pos=[],col=[],color=new T.Color()
      for(let i=0;i<f.size;i+=32){
        const xyz=[0,4,8].map(o=>data.getFloat32(i+o,true))
        if(!xyz.every(v=>Number.isFinite(v)&&Math.abs(v)<1e10))throw Error('Invalid splat coordinates.')
        if(data.getUint8(i+27)<2)continue
        pos.push(...xyz)
        color.setRGB(data.getUint8(i+24)/255,data.getUint8(i+25)/255,data.getUint8(i+26)/255,T.SRGBColorSpace)
        col.push(color.r,color.g,color.b)
      }
      if(!pos.length)throw Error('No visible points in this file.')
      dispose(local);local=points(pos,col,.052);local.geometry.center();local.geometry.computeBoundingSphere()
      local.geometry.scale(...Array(3).fill(2.1/(local.geometry.boundingSphere.radius||1)))
      stop();reset(false);show('local')
    }catch(err){notice(err.message)}
  }
  capture()
}
function showLiteLinks(){
  $('studio').classList.add('no-webgl')
  const stage=$('model').parentElement
  stage.classList.remove('expanded')
  notice('This studio needs WebGL 2. Explore a Lite scene without hardware acceleration.')
  document.querySelector('.copy p').textContent='Orbit the train or bonsai in a software point preview. You can also compare the four- and five-photo experiments.'
}
$('model').addEventListener('webglcontextlost',showLiteLinks)
try{studio()}catch(e){console.warn(e);showLiteLinks()}
