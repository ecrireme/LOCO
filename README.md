# LOCO: Local Light-Aware Object Compositing

![LOCO teaser](assets/teaser.png)

*(a) LOCO adapts the inserted object's appearance to the local lighting at the insertion location.
(b) LOCO-bench provides physically captured ground-truth composites of the same object at different
locations within a scene.*

Training and inference code for the LOCO compositing model (FLUX.1-dev + LoRA) with **illumination
augmentation**: frames of a monocular video are re-used as virtual spotlights to relight each training
scene while it is being loaded.

This repository contains the code to train the model and to run it on a test set.

```
run.py                       entry point (hydra); train or test depending on app.phase
cfg/exp/paths.yaml           *** fill in your dataset locations here ***
cfg/exp/loco_flux_finetune.yaml   training
cfg/exp/loco_flux_test.yaml       inference on a test yaml (e.g. LOCO-bench)
cfg/app/loco/v0.yaml         relighting / augmentation parameters (lights, BRDF, crops)
cfg/app/loco/flux.yaml       model, LoRA, optimizer, loss and data-mixture settings
app/loco/loco_v0.py          relighting: shadow mapping, Disney BRDF shading, light sampling, batch permutation
app/loco/flux/               Lightning module (models/flux.py), FLUX transformer with shared-PE conditioning
data/zarr/training/          RAWDataset: reader for the processed LOCO scenes
data/loco/training/          loaders for the auxiliary datasets and the test-set reader (test.py)
utils/                       geometry / image helpers, run management
```

## Setup

```bash
conda create -n loco python=3.12 -y && conda activate loco
pip install -r requirements.txt
huggingface-cli login     # FLUX.1-dev is gated: accept the license on the Hub first
```

Tested with CUDA 12.8 (versions in `requirements.txt`). The text-encoder outputs for the fixed prompt
are cached in `app/loco/flux/models/prompt_cache.pt`, so CLIP/T5 are never loaded at train or test time.

## Checkpoint and data

The trained **checkpoint** (`last.ckpt`, 89 MB: LoRA adapters and a few additional modules; the FLUX.1-dev
base weights are not included) is hosted on the Hugging Face Hub at
[jinseo-jeong/LOCO](https://huggingface.co/jinseo-jeong/LOCO):

```bash
hf download jinseo-jeong/LOCO last.ckpt --local-dir /path/to/LOCO-ckpt
```

Pass the downloaded file as `app.pretrained_model=/path/to/LOCO-ckpt/last.ckpt`.

**LOCO-scenes-sample** (processed training scenes for a subset of our casual captures, 11 scenes, 15 GB) is
hosted on the Hugging Face Hub at
[jinseo-jeong/LOCO-scenes-sample](https://huggingface.co/datasets/jinseo-jeong/LOCO-scenes-sample):

```bash
hf download jinseo-jeong/LOCO-scenes-sample --repo-type dataset --local-dir /path/to/LOCO-scenes-sample
```

Pass the downloaded folder as `data.root`; the scenes sit at `<data.root>/loco/<scene>/` (layout below).
Scenes from the public video datasets are not redistributed.

**LOCO-bench** (760 background / object / ground-truth composite triplets, 2.6 GB) is hosted on the
Hugging Face Hub at [jinseo-jeong/LOCO-bench](https://huggingface.co/datasets/jinseo-jeong/LOCO-bench):

```bash
hf download jinseo-jeong/LOCO-bench --repo-type dataset --local-dir /path/to/LOCO-bench
```

Paths in `LOCO-bench/config.yaml` are relative to its `base_directory`, which ships as `.`; set it to the
absolute path of the downloaded folder before running inference from this repository.

**Laval test set** (30 DreamBooth objects at 76 positions in the 20 scenes of the Laval Indoor Spatially
Varying HDR dataset, 2,280 pairs, no ground truth) is in `benchmarks/laval/`: the test yaml, the insertion
boxes and the object images with their masks. The Laval scene images are not included; see
`benchmarks/laval/README.md` for how to download them and run the test.

## Inference

The test set is described by a yaml with a `base_directory` and a `data` list; each entry names the
background, the object reference and its mask, and a bbox file with `x1 y1 x2 y2` in background pixels
(this is the schema of `LOCO-bench/config.yaml`):

```yaml
base_directory: /path/to/LOCO-bench
data:
  - id: bg1_1_fg1_1
    background: background/bg1_1.jpg
    foreground: object/fg1.jpg
    foreground_mask: object_mask/fg1.png
    bbox: {file: bbox/bg1_1_fg1_1.txt}
```

```bash
torchrun --nproc_per_node=1 --standalone run.py -cn cfg/exp/loco_flux_test.yaml \
    app.pretrained_model=/path/to/last.ckpt \
    data.test_config.path=/path/to/LOCO-bench/config.yaml \
    log.name=loco_bench
```

Results are written to `logs/info/loco/loco_flux_test/loco_bench/image/test/gs-000000/`:

| file | content |
|---|---|
| `outer-bg-original-with-crop-pred_b-<i>.png` | final composite, pasted back into the full-resolution background |
| `crop-pred_b-<i>.png` | the 512x512 model output for the background crop |
| `crop-bg_b-<i>.png`, `ref_b-<i>.png`, `*-mask_b-<i>.png` | model inputs, for inspection |

`<i>` is the 0-based position of the entry in the test yaml. Sampling settings (steps, guidance scale,
background crop scale) are in `cfg/exp/loco_flux_test.yaml`.
`data.test_config.background_bbox_hole=True` blanks the bbox region of the background before compositing.

## Augmentation preview

To look at the illumination augmentation without training, relight a few batches of processed scenes and
write the results as images:

```bash
python run.py -cn cfg/exp/loco_augment_preview.yaml data.root=/path/to/scenes log.name=preview
```

Images go to `logs/info/loco/loco_augment_preview/preview/preview/org/`: `processed/` holds the augmented
training pairs (background, object, relit target), `reference/`, `mask/` and `light/` the inputs and sampled
lights, and `relighted/`, `relighted_mask/`, `light_mask/` the intermediate relighting outputs.
`app.preview.num_batches` sets how many batches are written.

## Training

### Data

1. **Illumination-augmented LOCO scenes** (`data.root`). One directory per video source
   (`loco`, `dl3dv`, `uco3d`, `mipnerf360`, `tanksandtemples`, ...),
   one sub-directory per scene:

   ```
   <data.root>/<source>/<scene>/
     org/<frame>.npz                      original (object-present) frame <frame> (0..N-1):
                                          image_png (PNG bytes, 1024 px long side), image_shape, original_size,
                                          depth (512x512, f16), normal (3x512x512, f16), reconstruct (3x512x512, f16, shading under the original illumination),
                                          albedo / roughness (uint8 + *_scale, *_offset), focal (2,), w2c (4x4)
     org/extra_data/visible_objects.npy   {frame -> [ids of objects visible in that frame]}
     org/extra_data/light_frames.npy      optional {object id -> {frame -> frames whose lighting may be used
                                          to relight that reference frame}}; without it all visible frames are used
     org/extra_data/view_sims.pt          optional view-similarity matrix (only used if app.view_sims=True)
     obj_<k>/<frame>.npz                  frame <frame> with object k removed, same keys as org/ minus
                                          focal / w2c, plus object_mask_png (mask of object k in the org/ frame)
   ```
   The reader expects the `npz_v2` format (`data.loco.data_format`).
2. **Auxiliary compositing datasets**:
   AnyInsertion, ORIDa, OpenImages, LVIS, VitonHD, FashionTryon, YouTube-VIS, YouTube-VOS, VIPSeg,
   UVO, MOSE, SA-1B (SAM), MVImageNet and DreamFuse. Expected directory
   layouts are those of the original releases (hints in `cfg/exp/paths.yaml`); see the loaders in
   `data/loco/training/`. MVImageNet uses the object list `data/loco/training/lists/mvimgnet.txt`.
3. A small validation yaml (same schema as the test yaml) for `data.test_config.path`; it is used for
   periodic previews during training.

Enter all locations in `cfg/exp/paths.yaml` (or pass them as `data.<Name>.root=...` overrides).

### Commands

```bash
torchrun --nproc_per_node=4 run.py -cn cfg/exp/loco_flux_finetune.yaml log.name=loco
```

Training starts from FLUX.1-dev with freshly initialised LoRA adapters; pass
`app.pretrained_model=<last.ckpt>` to continue from an existing LOCO checkpoint instead.

Checkpoints go to `logs/ckpt/<project>/<config>/<name>/` (Lightning `last.ckpt`, resumable), previews and
TensorBoard logs to `logs/info/...`. Set `wandb.offline=False wandb.entity=<you>` to log to W&B.
Batch size, schedule, data mixture and augmentation parameters are set in `cfg/exp/loco_flux_finetune.yaml`
and the config files it includes.

### Limitations

- **Large pose changes.** Composites can look unnatural when the object must appear in a pose far from
  the reference image.
- **Limited context.** The model sees only a crop around the insertion box, so it can misjudge the
  support surface (for example, a table versus mid-air).

The paper uses a fixed number of sampling steps and a fixed background crop scale for all samples. In practice, adjusting
`app.num_steps` or increasing `app.test_bg_expand_scale` per sample can give better results.

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The model checkpoint is derived from
FLUX.1-dev and is subject to the FLUX.1 [dev] Non-Commercial License.

