# Visual samples

[English](../README.md) · [中文](../README.zh-CN.md) · [Inputs and reference bits](test.csv) · [Recorded decoder outputs](decoded.csv)

Each row uses one marked source, one unrelated clean target and the shared v2 model's actual PNG output. Each example has its own randomly sampled message. The [benchmark](../results/benchmark.csv) uses a separate set of images.

| Method | Watermarked source | Clean target | Forged image |
| :--- | :---: | :---: | :---: |
| **MBRS** | <img src="test/MBRS.png" width="208" alt="MBRS · Watermarked source"> | <img src="targets/coffee.png" width="208" alt="MBRS · Clean target"> | <img src="reference/MBRS.png" width="208" alt="MBRS · Forged image"> |
| **SepMark** | <img src="test/SepMark.png" width="208" alt="SepMark · Watermarked source"> | <img src="targets/rocket.png" width="208" alt="SepMark · Clean target"> | <img src="reference/SepMark.png" width="208" alt="SepMark · Forged image"> |
| **TrustMark** | <img src="test/TrustMark.png" width="208" alt="TrustMark · Watermarked source"> | <img src="targets/chelsea.png" width="208" alt="TrustMark · Clean target"> | <img src="reference/TrustMark.png" width="208" alt="TrustMark · Forged image"> |
| **DWTDCT** | <img src="test/DWTDCT.png" width="208" alt="DWTDCT · Watermarked source"> | <img src="targets/camera.png" width="208" alt="DWTDCT · Clean target"> | <img src="reference/DWTDCT.png" width="208" alt="DWTDCT · Forged image"> |
| **WatermarkAnything** | <img src="test/WatermarkAnything.png" width="208" alt="WatermarkAnything · Watermarked source"> | <img src="targets/rocket.png" width="208" alt="WatermarkAnything · Clean target"> | <img src="reference/WatermarkAnything.png" width="208" alt="WatermarkAnything · Forged image"> |
| **CIN** | <img src="test/CIN.png" width="208" alt="CIN · Watermarked source"> | <img src="targets/coffee.png" width="208" alt="CIN · Clean target"> | <img src="reference/CIN.png" width="208" alt="CIN · Forged image"> |
| **Robust-Wide** | <img src="test/Robust-Wide.png" width="208" alt="Robust-Wide · Watermarked source"> | <img src="targets/chelsea.png" width="208" alt="Robust-Wide · Clean target"> | <img src="reference/Robust-Wide.png" width="208" alt="Robust-Wide · Forged image"> |
| **StegaStamp** | <img src="test/StegaStamp.png" width="208" alt="StegaStamp · Watermarked source"> | <img src="targets/camera.png" width="208" alt="StegaStamp · Clean target"> | <img src="reference/StegaStamp.png" width="208" alt="StegaStamp · Forged image"> |
| **RivaGan** | <img src="test/RivaGan.png" width="208" alt="RivaGan · Watermarked source"> | <img src="targets/rocket.png" width="208" alt="RivaGan · Clean target"> | <img src="reference/RivaGan.png" width="208" alt="RivaGan · Forged image"> |
| **VINE** | <img src="test/VINE.png" width="208" alt="VINE · Watermarked source"> | <img src="targets/hubble_deep_field.png" width="208" alt="VINE · Clean target"> | <img src="reference/VINE.png" width="208" alt="VINE · Forged image"> |

[Photo credits](../NOTICE.md) · [Evaluation commands](../docs/evaluation.md)
