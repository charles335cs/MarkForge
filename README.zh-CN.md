<h1 align="center">单图水印伪造</h1>

<p align="center"><strong>将一张图像中的后处理水印迁移到另一张图像</strong></p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="#可视化样例">可视化样例</a> ·
  <a href="#实验结果">实验结果</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="weights/README.md">模型权重</a>
</p>

只给一张带水印的照片，能否让另一张照片也解码出相同的水印？我们将单图水印伪造从 **MBRS、DWTDCT** 等基础场景扩展到大部分受测的后处理水印方法。在评测的 **10 种方法中，9 种方法的伪造图像平均比特解码准确率超过 90%**。

模型只接收一张带水印源图和一张干净目标图。它自动识别水印方法，估计源图中的水印残差，再根据目标图内容调整残差并叠加到目标图上。推理时无需干净源图、原始水印比特、方法标签或解码器。

## 可视化样例

| 水印方法 | 带水印源图 | 无水印目标图 | 伪造图像 |
| :--- | :---: | :---: | :---: |
| **Robust-Wide** | <img src="examples/test/Robust-Wide.png" width="208" alt="Robust-Wide · 带水印源图"> | <img src="examples/targets/chelsea.png" width="208" alt="Robust-Wide · 无水印目标图"> | <img src="examples/reference/Robust-Wide.png" width="208" alt="Robust-Wide · 伪造图像"> |
| **RivaGan** | <img src="examples/test/RivaGan.png" width="208" alt="RivaGan · 带水印源图"> | <img src="examples/targets/rocket.png" width="208" alt="RivaGan · 无水印目标图"> | <img src="examples/reference/RivaGan.png" width="208" alt="RivaGan · 伪造图像"> |
| **DWTDCT** | <img src="examples/test/DWTDCT.png" width="208" alt="DWTDCT · 带水印源图"> | <img src="examples/targets/camera.png" width="208" alt="DWTDCT · 无水印目标图"> | <img src="examples/reference/DWTDCT.png" width="208" alt="DWTDCT · 伪造图像"> |

[查看全部 10 组样例](examples/README.md) · [测试图片清单](examples/test.csv) · [伪造结果原图](examples/reference)

## 实验结果

每种方法使用相同的 100 对源图和目标图，共完成 **1,000 次迁移**，图像分辨率为 256 × 256。上面的展示样例另用公开照片生成。

| 水印方法 | 伪造图像比特解码准确率 ↑ | 伪造图像 PSNR（dB）↑ |
| :--- | ---: | ---: |
| MBRS | 98.79% | 46.19 |
| SepMark | 96.22% | 38.48 |
| TrustMark | 86.47% | 36.11 |
| DWTDCT | 99.41% | 45.64 |
| WatermarkAnything | 99.12% | 45.09 |
| CIN | 99.67% | 51.00 |
| Robust-Wide | 97.16% | 45.44 |
| StegaStamp | 90.21% | 32.06 |
| RivaGan | 99.16% | 43.65 |
| VINE | 93.62% | 44.85 |
| **平均** | **95.98%** | **42.85** |

用对应方法的解码器从伪造图像中提取水印，与嵌入源图时记录的原始比特逐位比对。PSNR 以干净目标图为参照。两项指标都先逐图计算再取平均。在本次测试中，TrustMark 的解码准确率最低，StegaStamp 的 PSNR 最低。结论限于本次测试的实现和消息长度。

[汇总表](results/benchmark.csv) · [逐图记录](results/per_image.csv) · [评测说明](docs/evaluation.md)

## 快速开始

使用 Python 3.10 或更新版本，支持 CPU 和 CUDA。安装与设备匹配的 PyTorch，将 [模型权重压缩包](weights/README.md) 解压到项目根目录，确认存在 `weights/single_full.pt`。

```bash
python -m pip install -r requirements.txt
python tools/verify_weights.py
python infer.py --source examples/test/Robust-Wide.png --target examples/targets/chelsea.png --output runs/first
```

打开 `runs/first/Robust-Wide.png` 查看伪造结果。每次运行使用新的输出目录，输入图像保持原样。默认输出 256 × 256，使用 `--native` 可以保留目标图原始分辨率。

### 批量测试

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --images runs/gallery
```

这两条命令会生成 10 张伪造图像并计算 PSNR。计算比特解码准确率还需要原始水印比特和匹配的解码结果。可以用下列命令离线核对随附样例，并从逐图记录重新汇总上面的实验表。

```bash
python evaluate.py --images examples/reference --decoded examples/decoded.csv
python tools/summarize.py
```

第一条命令核对 10 组示例，第二条汇总 1,000 条实验记录。对新图片运行解码器的方法见[评测说明](docs/evaluation.md)。
