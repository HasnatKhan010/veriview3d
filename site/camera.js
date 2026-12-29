import * as T from 'three'
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js'
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js'

// Original rangefinder study. Units and optics are illustrative.
export function rangefinder(){
  const root=new T.Group()
  const mat=(color,metalness=.35,roughness=.45)=>new T.MeshStandardMaterial({color,metalness,roughness})
  const alloy=mat(0xc7cac8,.88,.31), white=mat(0xf8f8e8), black=mat(0x161819,.5,.38)
  const steel=mat(0x333639,.78,.29),rubber=mat(0x151617,.05,.73),orange=mat(0xff5215,.08,.54)
  const dark=mat(0x07090b),glass=mat(0x152836,.82,.13),red=mat(0xff3109)
  let seed=19
  const noise=Uint8Array.from({length:256*256},()=>((seed=seed*16807%2147483647)%256))
  const tex=new T.DataTexture(noise,256,256,T.RedFormat)
  tex.wrapS=tex.wrapT=T.RepeatWrapping;tex.repeat.set(3,2);tex.needsUpdate=true
  orange.bumpMap=tex;orange.bumpScale=.018
  function mesh(geo,m,x,y,z,rx=0,ry=0,rz=0){
    const obj=new T.Mesh(geo,m);obj.position.set(x,y,z);obj.rotation.set(rx,ry,rz);root.add(obj);return obj
  }
  const box=(x,y,z,w,h,d,r,m)=>mesh(new RoundedBoxGeometry(w,h,d,3,r),m,x,y,z)
  const disk=(x,y,z,r,d,m,up=false)=>mesh(new T.CylinderGeometry(r,r,d,96),m,x,y,z,up?0:Math.PI/2)
  function text(value,x,y,z,w,h,color='#faf9ed',back=false){
    const c=document.createElement('canvas');c.width=1024;c.height=192
    const ctx=c.getContext('2d');ctx.font='bold 135px Arial';ctx.textAlign='center';ctx.fillStyle=color
    ctx.fillText(value,512,148,1000)
    const map=new T.CanvasTexture(c);map.colorSpace=T.SRGBColorSpace
    mesh(new T.PlaneGeometry(w,h),new T.MeshBasicMaterial({map,transparent:true,alphaTest:.3}),x,y,z,0,back?Math.PI:0)
  }
  box(0,0,0,4.4,2.63,1.2,.23,black)
  box(0,-.17,0,4.44,1.94,1.24,.18,orange)
  box(0,.99,0,4.44,.65,1.24,.145,alloy)
  box(0,-1.18,0,4.41,.23,1.21,.1,alloy)
  box(0,.665,0,4.39,.04,1.205,.015,dark)
  box(-1.7,-.18,.59,.78,1.83,.44,.19,rubber)
  for(let j=0;j<15;j++)box(-1.72,-.94+j*.108,.802,.51,.026,.028,.013,steel)
  for(const sign of [-1,1]){
    box(sign*2.235,.42,0,.14,.3,.35,.055,steel)
    mesh(new T.TorusGeometry(.145,.033,12,32),alloy,sign*2.34,.42,0)
    disk(sign*1.98,-1.18,.606,.043,.014,steel)
  }
  box(1.53,.988,.62,.95,.47,.13,.06,black)
  box(1.53,.988,.689,.75,.32,.045,.035,glass)
  box(1.32,1.06,.715,.24,.035,.01,.004,alloy)
  box(.67,1,.62,.42,.34,.07,.038,steel)
  for(let j=0;j<6;j++)box(.53+j*.056,1,.656,.025,.24,.02,.005,white)
  disk(-.45,.995,.623,.119,.03,red)
  text('VERIVIEW',-1.36,.99,.625,1.17,.22,'#1c2123')
  text('V–35',1.68,-.9,.628,.62,.17)
  for(const [x,r] of [[-1.69,.348],[-.84,.236],[1.53,.38]]){
    disk(x,1.37,0,r,.19,black,true)
    disk(x,1.47,0,r*.98,.042,alloy,true)
    disk(x,1.492,0,r*.83,.024,steel,true)
    for(let i=0;i<44;i++){
      const a=i*Math.PI/22
      box(x+Math.cos(a)*r,1.39,Math.sin(a)*r,.019,.14,.019,.004,alloy)
    }
    if(x<0)disk(x,1.53,0,r*.6,.07,x< -1?red:alloy,true)
    else for(let i=0;i<12;i++){
      const a=i*Math.PI/6
      box(x+Math.sin(a)*.24,1.512,Math.cos(a)*.24,.02,.01,.082,.003,i?white:red).rotation.y=a
    }
  }
  box(.15,1.34,0,.86,.085,.69,.025,steel)
  for(const x of [-.2,.5])box(x,1.396,0,.115,.09,.7,.02,alloy)
  const x=.22,y=-.195
  for(const [z,r,d,m] of [[.67,1.04,.14,steel],[.765,1,.1,alloy],[.86,.97,.12,black],[1,.91,.17,steel],[1.1,.93,.04,alloy],[1.23,.94,.23,rubber],[1.41,.93,.14,black],[1.5,.91,.04,alloy],[1.63,.92,.23,steel],[1.77,.93,.06,black],[1.81,.875,.035,dark],[1.84,.685,.04,steel],[1.87,.65,.03,black],[1.89,.59,.018,glass]]){
    disk(x,y,z,r,d,m)
  }
  for(let i=0;i<128;i++){
    const a=i*Math.PI/64,s=Math.sin(a),c=Math.cos(a)
    for(const [z,r,d] of [[1.24,.945,.19],[1.63,.922,.18]]){
      box(x+s*r,y+c*r,z,.025,.038,d,.008,black).rotation.z=-a
    }
    if(i%4===0)box(x+s*.921,y+c*.921,1,.012,.014,i%16?.06:.12,.003,i===0?red:white).rotation.z=-a
  }
  for(const r of [.615,.668,.846,.898])mesh(new T.TorusGeometry(r,.009,8,96),r===.846?steel:black,x,y,1.867)
  for(const [label,mid] of [['V E R I V I E W',0],['1 : 1.8    35 mm',Math.PI]]){
    Array.from(label).forEach((ch,i)=>{
      if(ch===' ')return
      const a=mid+(i-(label.length-1)/2)*.111
      text(ch,x+Math.sin(a)*.755,y+Math.cos(a)*.755,1.844,.62,.114)
      root.children.at(-1).rotation.z=-a
    })
  }
  const lens=mesh(new T.SphereGeometry(.569,80,40),mat(0x13212a,.86,.1),x,y,1.89)
  lens.scale.z=.22
  for(let i=0;i<4;i++){
    mesh(new T.TorusGeometry(.28+i*.065,.008,8,96),i%2?glass:steel,x,y,2.004-i*.009)
  }
  disk(x,y,2.019,.232,.009,dark)
  disk(x-.205,y+.18,2.028,.052,.008,alloy)
  box(0,.06,-.631,3.08,1.74,.18,.09,rubber)
  box(0,.06,-.728,2.85,1.52,.04,.028,glass)
  text('VeriView 3D',0,.06,-.754,1.92,.34,'#e7ecee',true)
  for(let i=0;i<4;i++)disk(-1.85,.4-i*.36,-.65,.115,.11,steel)
  box(1.42,1.04,-.63,1,.52,.22,.08,rubber)
  box(1.42,1.04,-.75,.69,.33,.06,.04,glass)
  // Batch the machined parts by finish to keep the orbit responsive.
  const groups=new Map()
  for(const child of [...root.children]){
    if(child.material.transparent)continue
    child.updateMatrix()
    const g=child.geometry.index?child.geometry.toNonIndexed():child.geometry
    g.applyMatrix4(child.matrix)
    if(!groups.has(child.material))groups.set(child.material,[])
    groups.get(child.material).push(g)
    root.remove(child)
  }
  for(const [material,parts] of groups)mesh(mergeGeometries(parts),material,0,0,0)
  return root
}
