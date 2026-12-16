"""Source-isolated checkpoint compatibility gate, without benchmark outcomes.

Upstream classes: Arthur Dujardin, pytorch-pointcloud, Apache-2.0.
Only the three named class definitions and their key migration hook are compiled;
no upstream installer, package initializer or network code is executed.
"""
from pathlib import Path
import ast
import json
import typing
import warnings
import torch
from torch import nn, Tensor
from torch_geometric.nn import MLP, BatchNorm
from torch_geometric.utils import scatter
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]

class ClassificationModel(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes


def create_norm(name, channels, **kwargs):
    assert name == 'batch_norm'
    return BatchNorm(channels, **kwargs)


def create_pool(name):
    assert name == 'max'
    return lambda x, batch: scatter(x, batch, dim=0, reduce='max')


def load_model():
    namespace = dict(vars(typing))
    namespace.update(torch=torch, nn=nn, Tensor=Tensor, MLP=MLP, scatter=scatter,
                     ClassificationModel=ClassificationModel, create_norm=create_norm,
                     create_pool=create_pool, create_act=lambda *a, **k: nn.ReLU(),
                     ensure_list=lambda x: list(x) if isinstance(x, (list, tuple)) else [x],
                     AggrType=str, OptTensor=typing.Optional[Tensor], PoolLike=str,
                     warnings=warnings)
    selected = []
    for filename, names in [
        ('pointcloud-tnet.py', {'TNet'}),
        ('pointcloud-pointnet.py', {'PointNetEncoder', 'PointNetClassification', '_rename_former_out_norm_keys'}),
    ]:
        tree = ast.parse((ROOT/'sources'/filename).read_text())
        selected.extend(n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names)
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(module, 'source-isolated-pointnet', 'exec'), namespace)
    config = json.loads((ROOT/'sources/checkpoint-config.json').read_text())
    model = namespace['PointNetClassification'](**config['hparams'])
    model.load_state_dict(load_file(str(ROOT/'sources/model.safetensors')), strict=True)
    return model.eval()


def instrument(model, points, frozen=None):
    batch = torch.zeros(len(points), dtype=torch.long)
    enc = model.encoder
    if frozen is None:
        x = enc.stnet(points, batch)
        spatial = enc.stnet.running_transform.clone()
        x = enc.mlp1(x)
        x = enc.ftnet(x, batch)
        feature = enc.ftnet.running_transform.clone()
    else:
        spatial, feature = frozen
        x = enc.mlp1(points @ spatial[0]) @ feature[0]
    x = enc.out_act(enc.out_norm(enc.mlp2(x)))
    pooled = x.max(dim=0, keepdim=True).values
    return model.head(pooled), x, (spatial, feature)


if __name__ == '__main__':
    torch.set_num_threads(2)
    torch.manual_seed(1729)
    model = load_model()
    # Synthetic source-compatibility fixture only; no dataset labels or accuracy.
    points = torch.randn(64, 3)
    batch = torch.zeros(64, dtype=torch.long)
    with torch.inference_mode():
        reference = model(None, points, batch)
        observed, features, transforms = instrument(model, points)
        frozen, _, _ = instrument(model, points, transforms)
        selected = features.argmax(dim=0).unique()
        retained, _, _ = instrument(model, points[selected], transforms)
    result = {'strict_checkpoint_load': True, 'tensor_count': len(model.state_dict()),
              'reference_instrument_max_abs': (reference-observed).abs().max().item(),
              'frozen_full_max_abs': (reference-frozen).abs().max().item(),
              'frozen_critical_max_abs': (reference-retained).abs().max().item(),
              'synthetic_points':64, 'critical_points':len(selected),
              'scope':'synthetic compatibility only; not benchmark or independent conversion equivalence'}
    assert torch.allclose(reference, observed, rtol=1e-5, atol=1e-5)
    assert torch.allclose(reference, frozen, rtol=1e-5, atol=1e-5)
    assert torch.allclose(reference, retained, rtol=1e-5, atol=1e-5)
    (ROOT/'PREFLIGHT_MODEL.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
