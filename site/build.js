import {build} from 'esbuild'
import {mkdirSync,copyFileSync} from 'node:fs'
mkdirSync('dist',{recursive:true})
for (const file of ['index.html','style.css']) copyFileSync(file,'dist/'+file)
const font='node_modules/@fontsource-variable/public-sans/'
copyFileSync(font+'files/public-sans-latin-wght-normal.woff2','dist/public.woff2')
copyFileSync(font+'LICENSE','dist/OFL.txt')
copyFileSync('node_modules/three/LICENSE','dist/three-LICENSE.txt')
await build({entryPoints:['studio.js'],bundle:true,minify:true,outfile:'dist/app.js',format:'esm'})
