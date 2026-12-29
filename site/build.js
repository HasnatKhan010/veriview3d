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
const hash=createHash('sha256').update(readFileSync('railway/railway.spz')).digest('hex')
if(hash!=='aae13c370cab703b50ad643b296ee6331a5ffcaab567de3defc091a89e18d301')throw Error('Unexpected railway model')
mkdirSync('dist/railway',{recursive:true})
for(const file of ['index.html','railway.css','railway.spz','provenance.json'])copyFileSync('railway/'+file,'dist/railway/'+file)
copyFileSync('node_modules/@sparkjsdev/spark/LICENSE','dist/spark-LICENSE.txt')
await build({entryPoints:['railway/viewer.js'],bundle:true,minify:true,outfile:'dist/railway/railway.js',format:'esm'})
