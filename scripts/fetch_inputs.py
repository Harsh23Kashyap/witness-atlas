"""Download private research inputs by immutable URLs and verify before use."""
from pathlib import Path
import urllib.request,json,hashlib,zipfile
P=Path(__file__).resolve().parents[1]
items=[('sources/model.safetensors','https://huggingface.co/torch-pointcloud/pointnet.modelnet40.jiawei-ren/resolve/5a8d19dab6e031ba8daed747ab11d12572450636/model.safetensors','db9ed60476c78dfc60ed294d3d644e4b149d054b96902cd6ece09599dcca0762'),('data/modelnet40_ply_hdf5_2048.zip',json.loads((P/'DATA_RECEIPT.json').read_text())['url'],'f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7')]
for rel,url,digest in items:
 path=P/rel;path.parent.mkdir(exist_ok=True)
 if not path.exists():
  temp=path.with_suffix(path.suffix+'.part')
  with urllib.request.urlopen(url,timeout=60) as response,temp.open('xb') as output:
   while chunk:=response.read(1024*1024):output.write(chunk)
  assert hashlib.sha256(temp.read_bytes()).hexdigest()==digest
  temp.rename(path)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
with zipfile.ZipFile(P/'data/modelnet40_ply_hdf5_2048.zip') as z:
 for name in z.namelist():
  if any(t in name for t in ['ply_data_test','shape_names']):
   assert '..' not in Path(name).parts and not Path(name).is_absolute()
   out=P/'data'/Path(name).name
   if not out.exists():out.write_bytes(z.read(name))
print('Verifiedmodel/testdataready;researchinputsremainlocal')
