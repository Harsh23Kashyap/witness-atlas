"""Project saved outputs to public derived results; no raw coordinates or weights."""
from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1]
rows=[json.loads(x) for x in (R/'analysis/raw.jsonl').read_text().splitlines()]
config=json.loads((R/'sources/checkpoint-config.json').read_text())
records=[]
for r in rows:
 records.append({k:r[k] for k in ['id','label','arms']})
data={'classes':config['classes'],'records':records,'summary':json.loads((R/'analysis/summary.json').read_text()),'raw_sha256':hashlib.sha256((R/'analysis/raw.jsonl').read_bytes()).hexdigest(),'checkpoint_sha256':'db9ed60476c78dfc60ed294d3d644e4b149d054b96902cd6ece09599dcca0762','scope':'120 saved shapes, one third-party converted checkpoint; not live inference'}
b=(json.dumps(data,separators=(',',':'))+'\n').encode();(R/'site/data.json').write_bytes(b);(R/'site/data.sha256').write_text(hashlib.sha256(b).hexdigest()+'\n');print(len(b),hashlib.sha256(b).hexdigest())
