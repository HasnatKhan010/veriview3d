import {preview} from './preview.js'
import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {SparkRenderer,SplatMesh,SplatFileType} from '@sparkjsdev/spark'


const $=id=>document.getElementById(id),canvas=$('scene'),dialog=document.querySelector('dialog')
$('about').onclick=()=>dialog.showModal()
$('close').onclick=()=>dialog.close()
if(!document.fullscreenEnabled)$('full').hidden=true
$('full').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()
document.onfullscreenchange=()=>{
  const title=document.fullscreenElement?'Exit full screen':'Full screen'
  $('full').setAttribute('aria-label',title);$('full').title=title
}
const lite=new URLSearchParams(location.search).get('lite')==='1'
let failed=false
function mode(usePreview){
  const url=new URL(location.href)
  url.searchParams.set('lite',usePreview?'1':'0')
  location.replace(url)
}
function fail(error){
  if(failed)return
  failed=true
  if(!lite){
    console.warn('Trying software preview',error)
    mode(true)
    return
  }
  console.error(error)
  $('loading').hidden=false
  $('message').textContent='The 3D preview could not load. '+(error?.message||'Check your connection and retry.')
  const retry=document.createElement('button')
  retry.textContent='Retry full scene';retry.onclick=()=>mode(false)
  $('loading').append(retry)
  document.querySelector('progress').hidden=true
  $('fallback').hidden=false
}
canvas.addEventListener('webglcontextlost',fail)
window.addEventListener('unhandledrejection',event=>fail(event.reason))
window.addEventListener('error',event=>{if(event.error)fail(event.error)})
async function start(){
  const tour=JSON.parse($('tour').textContent)
  const toggle=document.createElement('button')
  toggle.textContent=lite?'Full 3D':'Lite'
  toggle.onclick=()=>mode(!lite)
  $('about').before(toggle)
  if(lite)$('message').textContent='Loading a lighter 3D point preview…'
  const software=lite?await preview(canvas,'./preview.bin'):null
  const renderer=lite?null:new T.WebGLRenderer({canvas,antialias:false})
  if(renderer)renderer.debug.onShaderError=()=>fail(Error('Shader compilation failed'))
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(tour.fov,1,.01,1000)
  renderer?.setClearColor(0x15191d)
  const keys=tour.frames.map(({matrix,distance})=>{
    const m=new T.Matrix4().fromArray(matrix)
    return {pos:new T.Vector3().setFromMatrixPosition(m),q:new T.Quaternion().setFromRotationMatrix(m).normalize(),distance}
  })
  const path=new T.CatmullRomCurve3(keys.slice(0,10).map(k=>k.pos))
  let controls,playing=false,position=0
  function view(at){
    const i=Math.floor(at),a=keys[i],b=keys[Math.min(i+1,keys.length-1)],f=at-i
    if(at<=9)path.getPoint(at/9,camera.position)
    else camera.position.copy(a.pos)
    camera.quaternion.slerpQuaternions(a.q,b.q,f)
    camera.up.set(0,1,0).applyQuaternion(camera.quaternion)
    camera.updateMatrixWorld()
    position=at
    $('seek').value=Math.min(at,9)*100
  }
  function attach(){
    controls?.dispose()
    // OrbitControls looks at the origin on construction. Preserve the calibrated direction first.
    const forward=camera.getWorldDirection(new T.Vector3())
    controls=new OrbitControls(camera,canvas)
    controls.target.copy(camera.position).addScaledVector(forward,keys[Math.round(position)].distance)
    controls.rotateSpeed=.38;controls.panSpeed=.55;controls.zoomSpeed=.65
    controls.minDistance=.14;controls.maxDistance=4
    controls.enableDamping=true;controls.dampingFactor=.14
    controls.update()
  }
  function pause(){
    if(!playing)return
    playing=false;$('play').textContent='Play tour';attach()
  }
  function jump(at){
    pause();view(at);attach()
    if([...$('pose').options].some(o=>+o.value===at))$('pose').value=at
    else $('pose').value='path'
  }
  function resize(){
    camera.aspect=innerWidth/innerHeight
    camera.fov=Math.min(80,tour.fov*Math.max(tour.padding,(tour.widthFactor??1.74)/camera.aspect))
    camera.updateProjectionMatrix()
    if(lite)return software.resize()
    renderer.setPixelRatio(Math.min(devicePixelRatio,1.5,Math.sqrt(2350000/(innerWidth*innerHeight))))
    renderer.setSize(innerWidth,innerHeight,false)
  }
  resize();addEventListener('resize',resize);jump(0)
  if(lite){
    $('count').textContent='Lite · 3D point preview'
  }else{
    scene.add(new SparkRenderer({renderer,sortRadial:false,enableLod:false,focalAdjustment:1}))
    const model=new SplatMesh({url:tour.asset,fileType:SplatFileType.SPZ,extSplats:true,enableLod:false,
      onProgress:e=>{
        const pct=Math.min(1,e.loaded/(e.total||tour.bytes))
        document.querySelector('progress').value=pct
        $('message').textContent=pct>=1?'Preparing the 3D scene…':'Loading the 3D scene · '+Math.round(100*pct)+'%'
      }})
    scene.add(model);await model.initialized
    if(model.numSplats!==tour.points)throw Error('Unexpected model point count')
    model.maxSh=tour.degree;model.updateGenerator()
    $('count').textContent=model.numSplats.toLocaleString('en-US')+` Gaussians · ${tour.photos}-photo capture`
  }
  $('play').onclick=()=>{
    if(playing)return pause()
    if(position>=9)view(0)
    playing=true;controls.enabled=false;$('play').textContent='Pause tour'
  }
  $('pose').onchange=e=>jump(Number(e.target.value))
  $('seek').oninput=e=>jump(+e.target.value/100)
  $('reset').onclick=()=>jump(0)
  canvas.addEventListener('pointerdown',pause,true)
  canvas.addEventListener('wheel',pause,true)
  canvas.onkeydown=e=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-','Home'].includes(e.key))return
    e.preventDefault();pause()
    if(e.key==='Home')return jump(0)
    const offset=camera.position.clone().sub(controls.target)
    if(e.key==='ArrowLeft'||e.key==='ArrowRight')offset.applyAxisAngle(camera.up,e.key==='ArrowLeft'?-.05:.05)
    else if(e.key==='ArrowUp'||e.key==='ArrowDown')offset.applyAxisAngle(new T.Vector3(1,0,0).applyQuaternion(camera.quaternion),e.key==='ArrowUp'?-.05:.05)
    else offset.multiplyScalar(e.key==='-'?1.1:.9)
    camera.position.copy(controls.target).add(offset);controls.update()
  }
  let ready=false, last=performance.now()
  function animate(now){
    if(failed)return
    const dt=Math.min(.1,(now-last)/1000);last=now
    if(playing&&!dialog.open){
      view(Math.min(9,position+dt*.42))
      $('pose').value='path'
      if(position>=9)jump(9)
    }else if(!playing)controls.update()
    if(lite)software.draw(camera)
    else renderer.render(scene,camera)
    if(!ready){
      ready=true
      $('loading').hidden=true
      document.querySelector('footer').hidden=false
    }
    if(lite)requestAnimationFrame(animate)
  }
  if(lite)requestAnimationFrame(animate)
  else renderer.setAnimationLoop(animate)
}
start().catch(fail)
