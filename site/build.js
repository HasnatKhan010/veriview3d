import {gunzipSync} from 'node:zlib'
import {build} from 'esbuild'
import {mkdirSync,copyFileSync} from 'node:fs'
mkdirSync('dist',{recursive:true})
for (const file of ['index.html','style.css','horizon.svg']) copyFileSync(file,'dist/'+file)
copyFileSync('../docs/assets/cover.svg','dist/cover.svg')
const font='node_modules/@fontsource-variable/public-sans/'
copyFileSync(font+'files/public-sans-latin-wght-normal.woff2','dist/public.woff2')
copyFileSync(font+'LICENSE','dist/OFL.txt')
copyFileSync('node_modules/three/LICENSE','dist/three-LICENSE.txt')
await build({entryPoints:['studio.js'],bundle:true,minify:true,outfile:'dist/app.js',format:'esm'})

import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
// Read the v3 SPZ base colors and positions once at build time. No WASM,
// compressed file decoder or WebGL support is needed for the preview.
function previewBytes(raw,count){
  const result=Buffer.alloc(16*Math.min(count,360000))
  const stride=Math.max(1,count/360000)
  let end=0
  for(let cursor=0;cursor<count&&end<result.length;cursor+=stride){
    const i=Math.floor(cursor)
    const opacity=raw[16+9*count+i]
    if(opacity<65)continue
    for(let axis=0;axis<3;axis++){
      const pos=raw.readIntLE(16+9*i+axis*3,3)/2**raw[13]
      result.writeFloatLE(pos,end+axis*4)
      const base=raw[16+10*count+i*3+axis]
      result[end+12+axis]=Math.max(0,Math.min(255,Math.round(127.5+(base-127.5)*.282095/.15)))
    }
    const start=16+13*count+3*i
    const [a,b,c]=[raw[start],raw[start+1],raw[start+2]]
    result[end+15]=a+b+c-Math.min(a,b,c)-Math.max(a,b,c)
    end+=16
  }
  return result.subarray(0,end)
}

for(const name of ['railway','bonsai']){
  const tour=JSON.parse(readFileSync(name+'/tour.json','utf8'))
  const provenance=JSON.parse(readFileSync(name+'/provenance.json','utf8'))
  const model=readFileSync(name+'/'+name+'.spz')
  const hash=createHash('sha256').update(model).digest('hex')
  if(hash!==provenance.asset_sha256||model.length!==tour.bytes||tour.asset!=='./'+name+'.spz')
    throw Error('Unexpected model for '+name)
  const header=gunzipSync(model)
  if(header.toString('ascii',0,4)!=='NGSP'||header.readUInt32LE(4)!==3||
     header.readUInt32LE(8)!==tour.points||header[12]!==tour.degree)
    throw Error('Unsupported SPZ format or scene metadata for '+name)
  if(tour.frames.length!==14||tour.frames.some(frame=>frame.matrix.length!==16||!(frame.distance>0)))
    throw Error('Invalid camera path for '+name)
  mkdirSync('dist/'+name,{recursive:true})
  writeFileSync('dist/'+name+'/preview.bin',previewBytes(header,tour.points))
  for(const file of [name+'.spz','provenance.json','tour.json'])
    copyFileSync(name+'/'+file,'dist/'+name+'/'+file)
}
copyFileSync('railway/railway.css','dist/railway/railway.css')
copyFileSync('node_modules/@sparkjsdev/spark/LICENSE','dist/spark-LICENSE.txt')
await build({entryPoints:['railway/viewer.js'],bundle:true,minify:true,outfile:'dist/railway/railway.js',format:'esm'})

const version=createHash('sha256').update(readFileSync('dist/railway/railway.js')).digest('hex').slice(0,12)
for(const name of ['railway','bonsai']){
  const tour=readFileSync(name+'/tour.json','utf8')
  const html=readFileSync(name+'/index.html','utf8')
    .replace('railway.js"', 'railway.js?v='+version+'"')
    .replace('<script type="module"', '<script type="application/json" id="tour">'+tour+'</script><script type="module"')
  writeFileSync('dist/'+name+'/index.html',html)
}
