<h1 align="center">MarkForge</h1>

<p align="center"><strong>将一张图像中的后处理水印迁移到另一张图像</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#可视化样例">可视化样例</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="weights/README.md">模型权重</a> ·
  <a href="https://pypi.org/project/markforge-ai/">PyPI</a>
</p>

给定一张带水印的源图 **A** 和一张干净的目标图 **B**，MarkForge 将 A 的水印迁移到 B 的副本上。推理只需要两张图片，无需指定水印方法，也无需提供原始消息或解码器。

![MarkForge 残差估计与融合](docs/architecture.png)

图中展示了残差估计与融合过程。实际推理时，融合后的残差在加到 B 之前还会经过两次调整。第一步结合 A 和 B 的图像特征修正残差，第二步根据 B 的局部纹理和频带信息调整残差的空间分布。

## 可视化样例

| 水印方法 | 带水印源图 | 无水印目标图 | 迁移图像 |
| :--- | :---: | :---: | :---: |
| **Robust-Wide** | <img src="examples/test/Robust-Wide.png" width="208" alt="Robust-Wide · 带水印源图"> | <img src="examples/targets/chelsea.png" width="208" alt="Robust-Wide · 无水印目标图"> | <img src="examples/reference/Robust-Wide.png" width="208" alt="Robust-Wide · 迁移图像"> |
| **RivaGan** | <img src="examples/test/RivaGan.png" width="208" alt="RivaGan · 带水印源图"> | <img src="examples/targets/rocket.png" width="208" alt="RivaGan · 无水印目标图"> | <img src="examples/reference/RivaGan.png" width="208" alt="RivaGan · 迁移图像"> |
| **DWTDCT** | <img src="examples/test/DWTDCT.png" width="208" alt="DWTDCT · 带水印源图"> | <img src="examples/targets/camera.png" width="208" alt="DWTDCT · 无水印目标图"> | <img src="examples/reference/DWTDCT.png" width="208" alt="DWTDCT · 迁移图像"> |

[查看全部 10 组样例](examples/README.md) · [测试图片清单](examples/test.csv) · [迁移结果原图](examples/reference)

## 实验结果

同一套权重在 10 种水印方法上各测试 200 对图像，共 **2,000 次迁移**，分辨率为 256 × 256。CIN 未参与这套权重的训练和选轮。展示样例使用另一组公开图片。

| 水印方法 | 迁移图像比特解码准确率 ↑ | 目标图 PSNR（dB）↑ |
| :--- | ---: | ---: |
| MBRS | 97.27% | 41.73 |
| SepMark | 92.20% | 36.11 |
| TrustMark | 75.11% | 40.99 |
| DWTDCT | 96.17% | 45.72 |
| WatermarkAnything | 99.92% | 36.94 |
| CIN | 99.80% | 39.43 |
| Robust-Wide | 96.87% | 42.57 |
| StegaStamp | 67.94% | 32.39 |
| RivaGan | 97.73% | 42.91 |
| VINE | 96.41% | 36.79 |
| **平均** | **91.94%** | **39.56** |

解码准确率按迁移图像读出的比特与源图嵌入的原始比特计算。PSNR 以干净目标图 B 为参照。先在各方法内逐图平均，再对 10 种方法等权平均。我们根据这组测试的综合均值选择了公开权重，结果只代表该模型在这批图像上的表现。

[汇总表](results/benchmark.csv) · [逐图记录](results/per_image.csv) · [评测说明](docs/evaluation.md)

## 快速开始

下面的命令使用仓库中的推理代码和[配套权重](weights/README.md)。[PyPI 包](https://pypi.org/project/markforge-ai/) 独立发布，复现本页结果请使用本仓库。

安装与 CPU 或 CUDA 环境匹配的 PyTorch，在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
curl -fL https://github.com/charles335cs/MarkForge/releases/download/inference/markforge-weights.zip -o markforge-weights.zip
python -m zipfile -e markforge-weights.zip .
python tools/verify_weights.py
python infer.py --source examples/test/Robust-Wide.png --target examples/targets/chelsea.png --output runs/first
```

打开 `runs/first/Robust-Wide.png` 查看迁移结果。每次运行使用新的输出目录，输入图像保持原样。默认输出 256 × 256，使用 `--native` 可以保留目标图原始分辨率。

### 批量测试

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --images runs/gallery
```

这两条命令会生成 10 张迁移图像并计算 PSNR。计算比特解码准确率还需要原始水印比特和匹配的解码结果。可以用下列命令离线核对随附样例，并从逐图记录重新汇总上面的实验表。

```bash
python evaluate.py --images examples/reference --decoded examples/decoded.csv
python tools/summarize.py
```

第一条命令核对 10 组示例，第二条汇总 2,000 条实验记录。对新图片运行解码器的方法见[评测说明](docs/evaluation.md)。

[示例图片来源和第三方许可](NOTICE.md) · 请仅在自有或已获授权的图像上进行测试。
