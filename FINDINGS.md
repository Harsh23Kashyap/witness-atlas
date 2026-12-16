# PointNet retention — first findings

Scope: 120 prospectively hash-selected ModelNet40 HDF5 test shapes (three per class), 1,024 points each, one third-party converted ModelNet-C PointNet checkpoint. No original-author checkpoint or published accuracy reproduction claim.

## First run

All 120 records completed in 6.60 seconds on CPU with two Torch threads. This is total diagnostic collection time, not a controlled timing benchmark or acceleration result. The run was frozen at protocol cd486a2 and implementation 878df29; first outcomes preserved in 62360e6. No scored rerun or tuning.

| Retention arm | Logits preserved within registered tolerance | Original top-1 retained | Correct labels | Mean points |
|---|---:|---:|---:|---:|
| Full input |120/120|120/120|101/120|1024|
| Final witnesses, frozen original transforms |120/120|120/120|101/120|334.51|
| Final witnesses, recomputed transforms |0/120|119/120|100/120|334.51|
| All-three-pool witness union |120/120|120/120|101/120|578.13|
| Uniform, final-sized |0/120|114/120|100/120|334.51|
| Uniform, union-sized |0/120|116/120|97/120|578.13|
| Farthest-point, final-sized |0/120|118/120|101/120|334.51|
| Farthest-point, union-sized |0/120|119/120|100/120|578.13|

The primary paired preservation difference is +100 percentage points,120 fixes/0 losses/0 ties. The registered within-sample bootstrap CI is [100,100] percentage points because every observed pair has the same outcome; that degenerate interval does not establish certainty on other shapes, models, preprocessing or implementations. Original class agreement is a separate and much less sensitive outcome: final witnesses already retain119/120 predictions.

## What the extension does

The paper's fixed per-point max-pool argument becomes a compositional retention rule for this full network: retain witnesses from the input alignment max, feature alignment max and final descriptor max. Preserving each earlier pool fixes the transform used by the next stage. In this run the union retained 56.46% of input points on average and reproduced original logits exactly in saved float32 outputs. This is an evidence-preserving subset construction, not a better classifier or a claim of a new theorem. It requires a full original forward pass; no inference speedup follows. It also preserves incorrect predictions.

Random and geometric controls retain the same numbers of points but do not preserve logits within the registered tolerance here. This is measured only for this120-shape stratified diagnostic; never claim a dataset-wide accuracy improvement. The independently implemented functional validator checks raw logits and witness sets, but shares Torch primitives and checkpoint bytes; it does not validate the upstream conversion independently.

## Application direction

A retention audit desk can let a reviewer compare method, retained count, original-class agreement, logit drift and truth correctness for each saved shape, then export a source-bound comparison memo. Dataset redistribution terms are unresolved, so publish derived metrics/indices and an explicitly authored schematic rather than raw model meshes or benchmark point coordinates. Real result charts must remain separate from illustrative geometry. No browser-side model inference claim.

## Remaining work

Finish visual paper review, stronger control-selection checks, scientific seals, source/projection checks; implement and natively verify the application; curate a public snapshot with third-party notices, deploy/verify actual served bytes; update the campaign tracker and prepare an unsent outreach draft. No Gmail or outreach used.

## Retained protocol gap

The protocol requested transforms per arm. The first runner saved the original input/feature transforms and each arm's logits/indices, but did not save recomputed transforms separately for every arm. Keep this as an explicit artifact gap; do not describe the first run as satisfying that storage requirement. The independent functional forward recomputes each arm from pinned weights/inputs and confirms logits, but does not turn absent first-run transform arrays into originally saved evidence.
