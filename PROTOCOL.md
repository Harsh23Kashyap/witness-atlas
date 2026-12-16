# PointNet retention diagnostic — prospective protocol

No scored predictions have been read or collected. Synthetic compatibility gate only: 64 Gaussian points, strict 111-tensor checkpoint load, instrumented logits equal source-model logits; frozen subset difference 1.43e-6. First gate failed on missing packaging; dependency fixed, no benchmark rerun.

## Scope and question

One immutable third-party converted ModelNet-C PointNet checkpoint, not original-author weights. On a fixed stratified selection of ModelNet40 HDF5 test shapes, does preserving max-pool witnesses at all three pooling sites preserve the full network more reliably than preserving only the final pool witnesses? This is a compositional implementation diagnostic/application, with no novelty, state-of-the-art, speedup, or broad robustness claim. Informal search did not establish novelty; do not claim it.

## Inputs and cohort

Model SHA256 db9ed60476c78dfc60ed294d3d644e4b149d054b96902cd6ece09599dcca0762, HF revision 5a8d19dab6e031ba8daed747ab11d12572450636. Source classes from torch-pointcloud revision 0ffb538dcb2d65b671001c6c2e2649b17c4607f4; only named AST classes loaded, package initializers not executed. Framework Torch2.10/PyG2.8, CPU float32, two threads, eval/inference mode.

Data archive SHA256 f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7 matches loader MD5 5ae9e37d1527ff1500e41a7e9e2d50e4. Use two released test HDF5 shards only, first 1024 coordinates, no augmentation/recentering, original sorted 40-class labels. This input release is not asserted identical to checkpoint benchmark's release. No data-based tuning.

Select exactly three shapes per class by ascending SHA256 of `pointnet-retention-v1|<released-shape-id>`, ties by ID. 120 total. Freeze IDs and file hashes before inference. No filtering for baseline correctness. Do not read baseline predictions until complete run terminal. No adaptive reruns or tuned tolerance. Maximum 120 shapes /960 forwards (8 arms counting original), 30 minutes wall time. On interruption preserve partial file and inspect actual process; never restart merely because an observation timed out.

## Arms

From full input forward, collect argmax indices at spatial T-Net local max, feature T-Net local max, and final encoder max, choosing lowest original index in ties. Final-critical set = final maxima witnesses. Cascade set = union of all three sets, sorted original index. Proof: preserving first witnesses fixes input transform; with that fixed preserving second fixes feature transform; third then fixes global feature. Finite float32 GEMM differences remain possible. No renormalization or padding after removal.

Eight arms: original; final-critical/frozen full-input transforms (theorem-context check); final-critical/recomputed transforms; cascade/recomputed; deterministic uniform subsets matched to final-critical size and cascade size; deterministic farthest-point subsets matched to both sizes. Uniform RNG PCG64 seed derived from shape-ID SHA256 first8bytes, sorted selected indices. FPS starts index0, furthest squared Euclidean distance, lowest index ties, no label access.

## Outcomes and analysis

Primary: paired difference in fraction preserving original logits within torch allclose rtol=1e-4,atol=1e-4 between cascade and final-critical/recomputed across all120. Also report stricter max absolute error, original top1 agreement, subset sizes, ground-truth accuracy as descriptive only, and fixes/losses/ties. Preserve all logits/indices/transforms per arm. Frozen-critical is mechanism check, not a deployable compression independent of full input. Cascade also requires full original pass: no inference acceleration claim. Compare matched-size uniform and FPS; report if cascade retains most/all points.

Bootstrap 10000 resamples of whole shapes, fixed PCG64 seed1729, percentile95%CI for primary paired difference. Stratification is sampling design; no population-wide generalization from120. No independent model/checkpoint/data variants. Negative outcomes and controls remain visible. Independent validator recomputes set membership/max witnesses, arm arithmetic, and summaries from saved raw arrays; fresh source-model equivalence on fixed synthetic fixture remains separate.

## Publication

Private raw dataset/model source retained locally. No raw point-cloud redistribution assumed: publication application should use derived per-shape metrics and point-index maps unless source licensing is resolved. Public code/source excerpts retain Apache2.0 notices and source hashes; scholarly PDFs excluded. UI can show an explicitly authored illustrative point cloud separately from real saved result plots; never label illustration as a tested shape. Curated public snapshot only. No email send; candidate not counted published until actual release verified and tracker updated.
