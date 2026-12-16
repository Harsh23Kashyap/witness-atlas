"""Independent functional evaluation: no study model, AST loader or runner imports."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
import torch.nn.functional as F
import h5py
from safetensors.torch import load_file
P=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)
W=load_file(str(P/'sources/model.safetensors'))

def linear(x,p):return F.linear(x,W[p+'.weight'],W[p+'.bias'])
def norm(x,p):
    return F.batch_norm(x,W[p+'.running_mean'],W[p+'.running_var'],W[p+'.weight'],W[p+'.bias'],training=False,eps=1e-5)
def mlp(x,p,n,plain=False):
    for i in range(n):
        x=linear(x,f'{p}.lins.{i}')
        if not (plain and i==n-1):x=F.relu(norm(x,f'{p}.norms.{i}.module'))
    return x

def transform(x,p,k):
    local=mlp(x,p+'.local_nn',3)
    pooled=local.max(0,keepdim=True).values
    t=linear(mlp(pooled,p+'.global_nn',2),p+'.transform').reshape(k,k)+torch.eye(k)
    return t,local.argmax(0).unique().tolist()

def forward(x,frozen=None):
    if frozen is None:s,ws=transform(x,'encoder.stnet',3)
    else:s=frozen[0];ws=[]
    x=mlp(x@s,'encoder.mlp1',1)
    if frozen is None:t,wt=transform(x,'encoder.ftnet',64)
    else:t=frozen[1];wt=[]
    x=norm(mlp(x@t,'encoder.mlp2',2,True),'encoder.out_norm.module')
    wf=x.argmax(0).unique().tolist()
    y=mlp(x.max(0,keepdim=True).values,'head',3,True)[0]
    return y,(s,t),(ws,wt,wf)

rows=[json.loads(s) for s in (P/'analysis/raw.jsonl').read_text().splitlines()]
cohort=json.loads((P/'COHORT.json').read_text());assert len(rows)==120
summary={};maxdiff=0
with torch.inference_mode(),h5py.File(P/'data/ply_data_test0.h5') as h0,h5py.File(P/'data/ply_data_test1.h5') as h1:
 for r,c in zip(rows,cohort):
    assert all(r[k]==v for k,v in c.items())
    x=torch.from_numpy([h0,h1][c['shard']]['data'][c['index'],:1024])
    baseline,ts,ws=forward(x)
    assert r['spatial_witnesses']==sorted(ws[0]) and r['feature_witnesses']==sorted(ws[1])
    assert r['arms']['final']['indices']==sorted(ws[2])
    assert r['arms']['cascade']['indices']==sorted(set(sum([list(v) for v in ws],[])))
    for name,a in r['arms'].items():
        ids=a['indices'];assert ids==sorted(set(ids)) and 0<=min(ids)<=max(ids)<1024
        y,_,_=forward(x[ids],ts if name=='final_frozen' else None)
        saved=torch.tensor(a['logits']);delta=float((y-saved).abs().max());maxdiff=max(maxdiff,delta)
        assert torch.allclose(y,saved,rtol=1e-5,atol=1e-5),(r['id'],name,delta)
        assert a['prediction']==int(y.argmax())
        assert a['preserved']==bool(torch.allclose(baseline,y,rtol=1e-4,atol=1e-4))
        z=summary.setdefault(name,{'preserved':0,'top1_matches':0,'correct':0,'sizes':[]})
        z['preserved']+=int(a['preserved']);z['top1_matches']+=int(a['prediction']==int(baseline.argmax()));z['correct']+=int(a['prediction']==r['label']);z['sizes'].append(len(ids))
expected=json.loads((P/'analysis/summary.json').read_text())
for name,a in summary.items():
 for key in ['preserved','top1_matches','correct']:assert a[key]==expected[name][key]
 assert float(np.mean(a['sizes']))==expected[name]['mean_points']
report={'status':'passed','records':120,'arms':960,'functional_logit_max_abs_difference':maxdiff,'scope':'Independent direct torch-functional forward and witness/summary check; same Torch primitives and converted checkpoint, not an independent checkpoint conversion audit','raw_sha256':hashlib.sha256((P/'analysis/raw.jsonl').read_bytes()).hexdigest()}
(P/'analysis/independent-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
