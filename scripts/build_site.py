"""Build explicit runtime allowlist; private materials cannot enter this artifact."""
from pathlib import Path
import hashlib,json,shutil
P=Path(__file__).resolve().parents[1];out=P/'_site'
if out.exists():shutil.rmtree(out)
out.mkdir();files={}
for name in ['index.html','style.css','app.mjs','data.json','data.sha256']:
 raw=(P/'site'/name).read_bytes();(out/name).write_bytes(raw);files[name]=hashlib.sha256(raw).hexdigest()
(out/'publication-manifest.json').write_text(json.dumps({'files':files},indent=2)+'\n')
print('Built6runtimefiles')
