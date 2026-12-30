# Inference and evaluation

[English](../README.md) · [中文](../README.zh-CN.md) · [Visual samples](../examples/README.md)

## From two images to one output

1. A shared source encoder and a blind denoiser estimate two residuals from A. Image and residual statistics determine the reference profile weights and confidence.
2. The fusion stage combines these estimates with block and regional predictions when the corresponding profile weights are high enough.
3. The first adapter uses A, B and the fused residual. The target context module then adjusts the residual using local texture and frequency bands from B.
4. The renderer chooses a scale that keeps the squared error after rounding within the unadapted residual's budget for that target. It clips and rounds the output to RGB pixels.

`SingleTransfer` takes two uint8 RGB batches with matching shape `[N, 3, 256, 256]`. It returns `image` (uint8 RGB), `source_residual` (the shared predictor's estimate) and `target_delta` (the final scaled change before clipping and rounding). The two input files remain unchanged.

## New images

Run from the project root. Install the [weights](../weights/README.md) first. Input pairs may be listed in a CSV. Paths are relative to the CSV, and source basenames must be unique.

```csv
source,target
test/Robust-Wide.png,targets/chelsea.png
test/RivaGan.png,targets/rocket.png
```

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --images runs/gallery --manifest examples/test.csv
```

Inference reads only `source` and `target`. Each prediction uses the source filename stem and a PNG extension. The output directory also contains `predictions.json` with the filename, image dimensions, target PSNR and a digest of the output pixels. Run `python infer.py --help` for all options.

- `--device cpu` or `--device cuda` selects a device. The default prefers CUDA. Use `--batch-size 1` to reduce memory use. We generated the reference examples on CUDA with a batch size of two. CPU, batch size and library differences can change individual pixels.
- `--native` keeps the target resolution. Both inputs are resized to 256 × 256 for prediction. Only the estimated target delta is interpolated back to the target size before addition, clipping and rounding. Pass `--native` to evaluation too. Performance at arbitrary sizes is unverified.
- `--save-residuals` exports the estimated source residual as float32 and the actual output minus the clean target as int16. The arrays use HWC RGB and the 0–255 pixel scale.

## Decoding a new result

For measured bit accuracy, add `method` and `bits` to each input row, using the method and message recorded at embedding time. Keep bit strings as text, including leading zeros. See [test.csv](../examples/test.csv). The two optional readers below decode the newly generated pixels directly.

```bash
python -m pip install -r requirements-eval.txt
python evaluate.py --images runs/gallery --live DWTDCT
python evaluate.py --images runs/gallery --live RivaGan
```

Each live command selects the matching rows. For other methods, run the corresponding external decoder and write a UTF-8 CSV with columns `image,method,rgb_sha256,decoded_bits` as in [decoded.csv](../examples/decoded.csv). Use the digest from the matching `predictions.json` entry. It covers the decoded RGB bytes in row-major HWC order. Pass the file with `--decoded`, optionally with `--method` for a subset. Evaluation rejects missing or mismatched image digests.

```bash
python evaluate.py --images examples/reference --decoded examples/decoded.csv
```

This offline command checks the archived example readings. It does not launch the ten original readers. If the original payload is unknown, omit the decoder flags and report PSNR only. A message decoded from the source can contain errors.

## Benchmark

We used 200 distinct pairs of COCO photographs after locking the candidate models. The source and target images were center-cropped and resized to 256 × 256 with Lanczos resampling before embedding. Each method used the same pairs with independently sampled messages. The benchmark used CUDA and batches of 20 image pairs. All 2,000 outputs from the published checkpoint are included in the table.

For each of ten candidate checkpoints, one watermark method was held out during fitting and epoch selection. We published the checkpoint with the highest mean bit accuracy over the ten methods on this dataset. Its held-out method was CIN. This table describes one checkpoint on the selection data. Only the CIN row measures a method held out from fitting this checkpoint. Evaluating a new method or estimating performance independently of checkpoint selection requires separate data.

For each image, bit accuracy is the fraction of the original bits decoded correctly from the output PNG. PSNR uses a peak value of 255 and the mean squared error across all RGB samples of the output image and its corresponding clean target. We average per image within each method and give each method equal weight in the final row.

```bash
python tools/summarize.py
python -m unittest discover -s tests
```

The [anonymized records](../results/per_image.csv) let you recompute the [reported means](../results/benchmark.csv). The benchmark images and standalone reader checkpoints are not included.

## 中文说明

推理清单只需要 `source` 和 `target` 两列，路径相对于 CSV 文件。模型输出的 PNG 沿用源图文件名。评测默认计算迁移图像相对干净目标图的 PSNR。只有在已知原始水印比特并获得匹配解码结果时才计算比特准确率。

`--live` 支持现场解码 DWTDCT 和 RivaGan。其余方法需提供对应解码器的输出。`examples/decoded.csv` 仅适用于随附的参考 PNG，脚本会核对 RGB 像素摘要。`tools/summarize.py` 根据 2,000 条逐图记录重算实验表。

本表按同一套公开权重统计。该模型训练和选轮时留出 CIN。我们根据这批测试数据的平均比特准确率确定了公开哪套权重，因此表中均值不能用来估计未见方法的平均表现。
