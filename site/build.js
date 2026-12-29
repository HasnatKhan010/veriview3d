import {gunzipSync} from 'node:zlib'
import {build} from 'esbuild'
import {mkdirSync,copyFileSync} from 'node:fs'
mkdirSync('dist',{recursive:true})
for (const file of ['index.html','style.css']) copyFileSync(file,'dist/'+file)
const font='node_modules/@fontsource-variable/public-sans/'
copyFileSync(font+'files/public-sans-latin-wght-normal.woff2','dist/public.woff2')
copyFileSync(font+'LICENSE','dist/OFL.txt')
copyFileSync('node_modules/three/LICENSE','dist/three-LICENSE.txt')
await build({entryPoints:['studio.js'],bundle:true,minify:true,outfile:'dist/app.js',format:'esm'})

import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
for(const name of ['railway','bonsai']){
  const tour=JSON.parse(readFileSync(name+'/tour.json','utf8'))
  const provenance=JSON.parse(readFileSync(name+'/provenance.json','utf8'))
  const model=readFileSync(name+'/'+name+'.spz')
  const hash=createHash('sha256').update(model).digest('hex')
  if(hash!==provenance.asset_sha256||model.length!==tour.bytes||tour.asset!=='./'+name+'.spz')
    throw Error('Unexpected model for '+name)
  const header=gunzipSync(model).subarray(0,16)
  if(header.toString('ascii',0,4)!=='NGSP'||header.readUInt32LE(4)!==3||
     header.readUInt32LE(8)!==tour.points||header[12]!==tour.degree)
    throw Error('Unsupported SPZ format or scene metadata for '+name)
  if(tour.frames.length!==14||tour.frames.some(frame=>frame.matrix.length!==16||!(frame.distance>0)))
    throw Error('Invalid camera path for '+name)
  mkdirSync('dist/'+name,{recursive:true})
  for(const file of ['index.html',name+'.spz','provenance.json','tour.json'])
    copyFileSync(name+'/'+file,'dist/'+name+'/'+file)
}
copyFileSync('railway/railway.css','dist/railway/railway.css')
copyFileSync('node_modules/@sparkjsdev/spark/LICENSE','dist/spark-LICENSE.txt')
await build({entryPoints:['railway/viewer.js'],bundle:true,minify:true,outfile:'dist/railway/railway.js',format:'esm'})
