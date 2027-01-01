import crops from '../evidence/finish_crops.json' with {type:'json'}

const studies = {
  rhino: {
    title: 'Between the feet',
    text: 'Only one of four photos showed all four feet clearly. We let the masks shift slightly during fitting, then checked the new shape against every original view. Some feet still touch from behind.',
    metrics: {
      blocked: ['Blocked gap pixels', 'lower', 'Background between the legs that the reconstruction filled in.'],
      missing: ['Missing foreground', 'lower', 'Pixels inside the photographed silhouette that the model missed.'],
      extra: ['Extra foreground', 'lower', 'Model pixels extending beyond the photographed silhouette.'],
      iou: ['Silhouette overlap', 'higher', 'The intersection of the two silhouettes divided by their union. A perfect overlap scores 1.']
    }
  },
  flower: {
    title: 'The small print',
    text: 'Five photos captured a paperweight engraved with “Peace”. Giving darker strokes more weight made the letters easier to distinguish, but also made small placement errors more visible.',
    metrics: {
      edge_f1: ['Letter edge F1', 'higher', 'How closely the letter edges match the photo within two pixels. This does not measure spelling.'],
      contrast_ratio: ['Detail contrast', 'target', 'Fine detail relative to the photo. A value above 1 can indicate too much sharpening.'],
      detail_mae: ['High-pass error', 'lower', 'Average brightness error after removing broad shading. Sharper strokes can still be misplaced.']
    }
  }
}

const get=id=>document.getElementById(id)
const count=new Intl.NumberFormat('en-US')
const pixelKeys=['blocked','missing','extra']

export function compare(id,metric,frame){
  const rows=crops[id]
  const keys=frame==='all'?Object.keys(rows.previous):[frame]
  const pixels=pixelKeys.includes(metric)
  const score=method=>keys.reduce((sum,k)=>sum+rows[method][k][metric],0)/(pixels?1:keys.length)
  return {before:score('previous'),after:score('protected_ridge'),pixels}
}

export function initStudy(selectObject){
  let id='rhino'
  const metric=get('crop-metric'),view=get('crop-view')
  const buttons=document.querySelectorAll('[data-study]')
  function draw(){
    const key=metric.value
    const [,direction,description]=studies[id].metrics[key]
    const {before,after,pixels}=compare(id,key,view.value)
    const fmt=n=>pixels?count.format(n):n.toFixed(key==='detail_mae'?2:3)
    const change=after-before
    const delta=pixels&&before>0?Math.abs(change/before*100).toFixed(1)+'%':fmt(Math.abs(change))
    const word=change>0?'higher':'lower'
    const tip=direction==='target'?'Closer to 1 is better.':direction==='lower'?'Lower is better.':'Higher is better.'
    get('difference').textContent=change===0?'No change':delta+' '+word
    get('explanation').textContent=description+' '+tip
    const cap=Math.max(before,after,['iou','edge_f1','contrast_ratio'].includes(key)?1:0.001)
    get('crop-bars').replaceChildren(...[before,after].map((value,i)=>{
      const row=document.createElement('div')
      row.className='row'
      row.innerHTML=(i?'Protected + ridge':'Previous fit')+'<strong>'+fmt(value)+'</strong><i><em style="width:'+value/cap*100+'%"></em></i>'
      return row
    }))
  }
  function select(next){
    id=next
    for(const b of buttons)b.setAttribute('aria-pressed',String(b.dataset.study===id))
    const study=studies[id]
    get('story').textContent=study.title
    get('story-copy').textContent=study.text
    metric.replaceChildren(...Object.entries(study.metrics).map(([key,[name]])=>new Option(name,key)))
    const frames=Object.keys(crops[id].previous)
    view.replaceChildren(new Option('All '+frames.length+' crops','all'),
      ...frames.map(f=>new Option('Frame '+Number(f.slice(2,5)),f)))
    draw()
  }
  for(const b of buttons)b.onclick=()=>{select(b.dataset.study);selectObject(id)}
  metric.onchange=view.onchange=draw
  select(id)
}
