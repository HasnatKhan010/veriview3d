import test from 'node:test'
import assert from 'node:assert/strict'
import {compare} from './results.js'
import crops from '../evidence/finish_crops.json' with {type:'json'}
import trial from '../evidence/finish_trial.json' with {type:'json'}

test('gap counts are summed and lettering scores are averaged',()=>{
  const gaps=compare('rhino','blocked','all')
  assert.deepEqual(gaps,{before:1374,after:1093,pixels:true})
  const edges=compare('flower','edge_f1','all')
  assert.equal(edges.before.toFixed(3),'0.811')
  assert.equal(edges.after.toFixed(3),'0.831')
  assert.deepEqual(compare('rhino','missing','r_017.png'),{before:778,after:563,pixels:true})
})

test('each crop and full-view comparison uses a matching reserved frame',()=>{
  for(const id of ['box','rhino','flower']){
    const records=trial[id]
    const frames=records.previous.metrics.per_view.map(row=>row.image)
    assert.equal(new Set(frames).size,8)
    for(const method of ['protected_legs','protected_ridge']){
      assert.deepEqual(records[method].metrics.per_view.map(row=>row.image),frames)
    }
    if(!crops[id])continue
    for(const [frame,row] of Object.entries(crops[id].previous)){
      assert.ok(frames.includes(frame))
      for(const key of Object.keys(row)){
        const value=compare(id,key,frame)
        assert.ok(Number.isFinite(value.before)&&Number.isFinite(value.after))
      }
    }
  }
})
