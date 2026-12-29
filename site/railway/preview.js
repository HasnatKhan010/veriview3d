import {Matrix4} from 'three'

// Software depth buffer for browsers without WebGL 2. Retain the same cameras
// and controls as the full renderer, but approximate each footprint by a disc.
export async function preview(canvas,url){
  const response=await fetch(url)
  if(!response.ok)throw Error('Preview download failed (HTTP '+response.status+')')
  const raw=await response.arrayBuffer()
  if(raw.byteLength<16||raw.byteLength%16)throw Error('Incomplete 3D preview')
  const xyz=new Float32Array(raw),colors=new Uint32Array(raw),count=raw.byteLength/16
  const points=new Float32Array(count*4)
  for(let i=0;i<xyz.length;i+=4){
    points[i]=xyz[i];points[i+1]=xyz[i+1];points[i+2]=xyz[i+2]
    points[i+3]=Math.exp((colors[i+3]>>>24)/16-10)
  }
  const ctx=canvas.getContext('2d',{alpha:false})
  const previous=new Matrix4()
  const heads=new Int32Array(8192),next=new Int32Array(count)
  const xy=new Int32Array(count),size=new Uint8Array(count)
  const kernels=[]
  for(let r=0;r<=16;r++){
    const weights=[]
    for(let a=-r;a<=r;a++)for(let b=-r;b<=r;b++){
      weights.push(Math.exp(-2.8*(a*a+b*b)/Math.max(1,r*r)))
    }
    kernels.push(weights)
  }
  let w,h,image,pixels,dirty=true
  function resize(){
    const scale=Math.min(1,Math.sqrt(320000/(innerWidth*innerHeight)))
    w=canvas.width=Math.round(innerWidth*scale)
    h=canvas.height=Math.round(innerHeight*scale)
    image=ctx.createImageData(w,h)
    pixels=new Uint32Array(image.data.buffer)
    dirty=true
  }
  function draw(camera){
    camera.updateMatrixWorld()
    if(!dirty&&previous.equals(camera.matrixWorldInverse))return
    dirty=false
    const m=previous.copy(camera.matrixWorldInverse).elements
    const f=.5*h*camera.projectionMatrix.elements[5]
    heads.fill(-1);pixels.fill(0xff1d1915)
    for(let i=0;i<points.length;i+=4){
      const x=points[i],y=points[i+1],z=points[i+2]
      const d=-(m[2]*x+m[6]*y+m[10]*z+m[14])
      if(d<.015)continue
      const s=f/d
      const u=Math.round(w*.5+s*(m[0]*x+m[4]*y+m[8]*z+m[12]))
      const v=Math.round(h*.5-s*(m[1]*x+m[5]*y+m[9]*z+m[13]))
      if(u<0||v<0||u>=w||v>=h)continue
      const id=i/4,bin=Math.min(heads.length-1,Math.floor(6000/(1+d)))
      next[id]=heads[bin];heads[bin]=id
      xy[id]=v*w+u
      size[id]=Math.max(2,Math.min(16,Math.round(points[i+3]*s*2.6)))
    }
    // Back-to-front bins avoid a comparison sort while the camera moves.
    const rgba=image.data
    for(const first of heads){
      for(let id=first;id!==-1;id=next[id]){
        const u=xy[id]%w,v=(xy[id]-u)/w
        const r=size[id],kernel=kernels[r],color=colors[4*id+3]
        const red=color&255,green=(color>>8)&255,blue=(color>>16)&255
        for(let a=Math.max(-r,-v);a<=r&&v+a<h;a++){
          const left=Math.max(-r,-u)
          let idx=(a+r)*(2*r+1)+left+r
          let p=4*((v+a)*w+u+left)
          for(let b=left;b<=r&&u+b<w;b++,p+=4){
            const alpha=kernel[idx++]
            rgba[p]+=(red-rgba[p])*alpha
            rgba[p+1]+=(green-rgba[p+1])*alpha
            rgba[p+2]+=(blue-rgba[p+2])*alpha
          }
        }
      }
    }
    ctx.putImageData(image,0,0)
  }
  return {draw,resize}
}
