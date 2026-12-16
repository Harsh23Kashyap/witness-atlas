"""Validate all saved arithmetic, projection and frozen scientific file hashes."""
from pathlib import Path
import json,hashlib,math,struct
P=Path(__file__).resolve().parents[1]
for f,digest in json.loads((P/'SCIENTIFIC_SEALS.json').read_text())['files'].items():
 assert hashlib.sha256((P/f).read_bytes()).hexdigest()==digest,f
raw=[json.loads(x) for x in (P/'analysis/raw.jsonl').read_text().splitlines()]
assert len(raw)==120
cohort=json.loads((P/'COHORT.json').read_text())
summary=json.loads((P/'analysis/summary.json').read_text())
for r,c in zip(raw,cohort):
 assert all(r[k]==v for k,v in c.items())
 original=r['arms']['original']['logits'];assert len(original)==40
 for name,a in r['arms'].items():
  indices=a['indices'];scores=a['logits'];assert indices==sorted(set(indices)) and min(indices)>=0 and max(indices)<1024 and len(scores)==40
  assert all(math.isfinite(x) for x in scores)
  assert a['prediction']==max(range(40),key=lambda i:scores[i])
  assert a['max_abs_error']==max(abs(struct.unpack('<f',struct.pack('<f',x-y))[0]) for x,y in zip(scores,original))
  assert a['preserved']==all(abs(x-y)<=1e-4+1e-4*abs(y) for x,y in zip(scores,original))
 assert r['arms']['final_frozen']['indices']==r['arms']['final']['indices']
 assert r['arms']['cascade']['indices']==sorted(set(r['spatial_witnesses']+r['feature_witnesses']+r['arms']['final']['indices']))
for name in raw[0]['arms']:
 a=[r['arms'][name] for r in raw];s=summary[name]
 assert s['preserved']==sum(x['preserved'] for x in a)
 assert s['correct']==sum(x['prediction']==r['label'] for x,r in zip(a,raw))
 assert s['top1_matches']==sum(x['prediction']==r['arms']['original']['prediction'] for x,r in zip(a,raw))
 assert abs(s['mean_points']-sum(len(x['indices']) for x in a)/120)<1e-10
site=json.loads((P/'site/data.json').read_text())
assert site['records']==[{k:r[k] for k in ['id','label','arms']} for r in raw]
assert site['summary']==summary
assert hashlib.sha256((P/'site/data.json').read_bytes()).hexdigest()==(P/'site/data.sha256').read_text().strip()
print('Validated120records/960arms, allpublicprojections and13scientificseals')
