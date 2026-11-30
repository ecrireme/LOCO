# Laval test set

Test configuration used to evaluate LOCO on the
[Laval Indoor Spatially Varying HDR dataset](http://hdrdb.com/indoor-spatially-varying/): 30 objects from the
DreamBooth dataset are inserted at 76 positions in the 20 Laval scenes (3-5 positions per scene, at the
dataset's light-probe locations), giving 2,280 (object, background) pairs. There are no ground-truth
composites.

```
config.yaml                              the 2,280 pairs (paths relative to benchmarks/laval)
bbox/<object>__<scene>_<probe>.txt       "x1 y1 x2 y2" insertion box in background pixel coordinates
foreground/dreambooth_<subject>_<nn>.png object reference: crop of DreamBooth image <subject>/<nn>.jpg,
                                         pixels outside the object set to black
foreground_mask/<same name>.png          object mask (L mode) aligned with the foreground image
background/<scene>/<scene>_background.jpg   NOT INCLUDED: Laval scene image (see below)
DREAMBOOTH_REFERENCES_AND_LICENSES.txt   sources and licenses of the DreamBooth images
```

Each insertion box is the box at a probe location, shrunk to the aspect ratio of the object crop and centred.

## Backgrounds

The Laval scene images are not redistributed here. Download the scene archives from the dataset page and
keep the background image of each scene (the archives total about 8 GB; only the JPEG is needed):

```bash
cd benchmarks/laval && mkdir -p background && cd background
for s in 00 01 02 03 04 05 07 08 09 10 11 12 13 14 15 16 17 18 19 20; do
  curl -O https://hdrdb-public.s3.valeria.science/indoor_sv/scene$s.tar.gz
  tar -xzf scene$s.tar.gz scene$s/scene${s}_background.jpg && rm scene$s.tar.gz
done
```

If the links have moved, use the ones on the dataset page.

## Running

From the repository root:

```bash
torchrun --nproc_per_node=1 --standalone run.py -cn cfg/exp/loco_flux_test.yaml \
    app.pretrained_model=/path/to/last.ckpt \
    data.test_config.path=benchmarks/laval/config.yaml \
    log.name=laval
```

`base_directory` in `config.yaml` is relative to the repository root; change it if you run from elsewhere.

## Sources and licenses

The object images and masks are derived from the [DreamBooth dataset](https://github.com/google/dreambooth)
(Ruiz et al., CVPR 2023), released under CC BY 4.0; images sourced from Unsplash are under the Unsplash
license. Per-image sources are listed in `DREAMBOOTH_REFERENCES_AND_LICENSES.txt`.

The scenes are from the Laval Indoor Spatially Varying HDR dataset (Garon et al., CVPR 2019), available for
academic, non-profit or government-sponsored research; see the dataset page for its terms.
