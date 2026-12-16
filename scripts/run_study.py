"""Execute frozen 120-shape retention diagnostic once, writing each raw record."""
from pathlib import Path
import hashlib,json,time
import h5py
import numpy as np
import torch
from check_model import ROOT,load_model,instrument


def fps(x,k):
    chosen=[]; distances=np.full(len(x),np.inf); index=0
    for _ in range(k):
        chosen.append(index)
        distances=np.minimum(distances,((x-x[index])**2).sum(axis=1))
        distances[chosen]=-1
        index=int(distances.argmax())
    return sorted(chosen)


def main():
    target=ROOT/'analysis/raw.jsonl'
    assert not target.exists(), 'Refuse to overwrite first outcomes'
    cohort=json.loads((ROOT/'COHORT.json').read_text())
    torch.set_num_threads(2);model=load_model();started=time.monotonic()
    handles=[h5py.File(ROOT/f'data/ply_data_test{s}.h5') for s in [0,1]]
    with target.open('x') as out,torch.inference_mode():
        for number,row in enumerate(cohort,1):
            assert time.monotonic()-started<1800, 'Registered wall-time cap'
            a=handles[row['shard']]['data'][row['index'],:1024].astype(np.float32)
            x=torch.from_numpy(a);batch=torch.zeros(len(x),dtype=torch.long)
            logits,features,transforms=instrument(model,x)
            final=sorted(features.argmax(dim=0).unique().tolist())
            spatial_w=model.encoder.stnet.local_nn(x).argmax(dim=0).unique().tolist()
            prefeature=model.encoder.mlp1(x@transforms[0][0])
            feature_w=model.encoder.ftnet.local_nn(prefeature).argmax(dim=0).unique().tolist()
            cascade=sorted(set(final+spatial_w+feature_w))
            seed=int.from_bytes(hashlib.sha256(row['id'].encode()).digest()[:8],'big')
            rng=np.random.Generator(np.random.PCG64(seed))
            selection={'original':list(range(1024)), 'final_frozen':final,'final':final,'cascade':cascade,
                       'uniform_final':sorted(rng.choice(1024,len(final),replace=False).tolist()),
                       'uniform_cascade':sorted(rng.choice(1024,len(cascade),replace=False).tolist()),
                       'fps_final':fps(a,len(final)),'fps_cascade':fps(a,len(cascade))}
            arms={}
            for name,indices in selection.items():
                y=logits if name=='original' else instrument(model,x[indices],transforms if name=='final_frozen' else None)[0]
                arms[name]={'indices':indices,'logits':y[0].tolist(),'preserved':bool(torch.allclose(logits,y,rtol=1e-4,atol=1e-4)),
                            'max_abs_error':float((logits-y).abs().max()),'prediction':int(y.argmax())}
            record={**row,'arms':arms,'spatial_witnesses':sorted(spatial_w),'feature_witnesses':sorted(feature_w),
                    'spatial_transform':transforms[0][0].tolist(),'feature_transform':transforms[1][0].tolist()}
            out.write(json.dumps(record,separators=(',',':'))+'\n');out.flush()
            print(f'{number}/{len(cohort)} recorded',flush=True)
    for h in handles:h.close()
    (ROOT/'analysis/terminal.json').write_text(json.dumps({'records':len(cohort),'elapsed_seconds':time.monotonic()-started,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'status':'complete'},indent=2)+'\n')

if __name__=='__main__':main()
