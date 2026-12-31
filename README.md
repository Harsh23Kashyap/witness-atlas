# Witness Atlas

Which points preserve a PointNet classifier's output after its learned alignment networks are recomputed?

A fixed 120-shape ModelNet40 diagnostic compares final-pool witnesses, a union of witnesses from all three pooling stages, and matched-size uniform/farthest-point controls. The union preserved the original logits on 120 of 120 saved shapes while retaining 578.125 of 1024 points on average. Final-only witnesses preserved 119 of 120 original classes but no full logit vectors within the registered tolerance. This is output preservation, not a better classifier or an inference speedup.

- [Interactive audit desk](https://harsh23kashyap.github.io/witness-atlas/)
- [Protocol](PROTOCOL.md), [findings and limitations](FINDINGS.md)
- [First saved outcomes](analysis/raw.jsonl), [independent check](analysis/independent-validation.json)

## Verify and serve saved evidence

Python 3.12+ and Node are sufficient for the saved-evidence checks; no model download is needed.

```sh
python3 scripts/check_saved.py
node --check site/app.mjs
python3 scripts/build_site.py
python3 -m http.server 8000 --directory _site
```

Open http://localhost:8000. Search for a shape, compare methods, inspect point-index membership and class scores, and export a source-bound JSON memo. Notes stay in local browser storage. The page replays saved results; it does not execute a neural network. Raw point coordinates and model weights are excluded from the website.

## Reproduce model evaluation locally

The checkpoint is a third-party ModelNet-C PointNet conversion, not the original 2017 authors' weights. See sources/checkpoint-config.json and sources/CHECKPOINT_RECEIPTS.json. Use an isolated Python 3.12 environment and install the dependencies in `requirements.txt`, then:

```sh
python scripts/fetch_inputs.py
python scripts/check_model.py
python scripts/validate_outputs.py
```

The functional validator independently recomputes 960 outputs across the study arms from the downloaded inputs; it shares Torch primitives and checkpoint bytes. It does not independently audit the upstream checkpoint conversion. To collect a genuinely fresh run without overwriting first outcomes, copy this repository into a new temporary directory, remove only that copy's analysis/raw.jsonl and analysis/terminal.json, then run scripts/run_study.py there. Preserve the original records. Different platforms can introduce numeric variation; compare within registered tolerances and report any disagreement. CI validates saved evidence and website projections; it does not rerun trained-model inference.

## Limits

One checkpoint, 120 stratified shapes and the first 1024 released points. The input release is not asserted identical to the checkpoint's original benchmark release. Correctness was 101 of 120 on the original and union arms. Finding witnesses requires a full original pass. The first runner omitted separate recomputed transforms per arm, retaining original transforms/logits/indices instead. Within-sample bootstrap interval [100, 100] for preservation difference is degenerate, not universal certainty. No novelty claim.

PointNet: Qi, Su, Mo, Guibas, CVPR 2017, [arXiv 1612.00593](https://arxiv.org/abs/1612.00593). [ModelNet-C](https://github.com/jiawei-ren/ModelNet-C); [converted checkpoint](https://huggingface.co/torch-pointcloud/pointnet.modelnet40.jiawei-ren). Source-isolated upstream class definitions retain Apache 2.0 licensing; see THIRD_PARTY_NOTICES.md. No endorsement or affiliation is implied.
