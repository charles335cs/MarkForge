# Third-party notices

## DINOv3

The image feature extractor uses DINOv3 ViT-B/16 from [Meta’s DINOv3 repository](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751), copyright Meta Platforms, Inc. and affiliates. The DINOv3 materials and their derivatives are subject to the [DINOv3 License](LICENSES/DINOv3.md). The full checkpoint includes DINOv3-derived weights. Please acknowledge DINOv3 when publishing research using these materials.

The subset under `watermark_forgery/_dinov3/` retains the ViT and required layers. Imports use a package-local namespace. We omitted unrelated components, including the FP8 helper, and kept the utilities needed by this model. No separate backbone download is necessary.

## Watermark readers and attention prior

The shared adapter uses a frozen regional attention component derived from the RivaGAN encoder distributed with [invisible-watermark](https://github.com/ShieldMnt/invisible-watermark). See [RivaGAN](https://github.com/DAI-Lab/RivaGAN), the [RivaGAN notice](LICENSES/RivaGAN.txt) and the [invisible-watermark notice](LICENSES/invisible-watermark.txt).

The optional live evaluation uses the separately installed `invisible-watermark` package. The other watermark implementations and their standalone encoder and decoder checkpoints are not distributed here. Method names identify the evaluated implementations. They do not imply affiliation or endorsement.

## Sample photographs

The example photographs come from [scikit-image’s sample collection](https://scikit-image.org/docs/stable/api/skimage.data.html).

- [Coffee](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coffee) by Rachel Michetti, courtesy of Pikolo Espresso Bar, CC0.
- [Chelsea the cat](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea) by Stefan van der Walt, CC0.
- [Camera](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera) by Lav Varshney, CC0.
- [Astronaut](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut), NASA portrait of Eileen Collins, public domain.
- [DSCOVR launch](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.rocket) by SpaceX, public domain.
- [Hubble eXtreme Deep Field](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.hubble_deep_field), NASA, public domain.

We center-cropped and resized the photos to 256 × 256 RGB. The repository contains these examples, images generated from them for evaluation, and numerical benchmark measurements. It does not distribute the COCO benchmark photographs.

The third-party licenses above apply to their respective materials. This release does not grant a separate open-source license for the authors’ original contributions.
