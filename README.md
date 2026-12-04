<div align="center">
<h2>StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory</h2>

<a href="https://arxiv.org/abs/2611.41415v1"><img src="https://img.shields.io/badge/arXiv-2611.41415-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://charlie839242.github.io/StreamTAP3D-page/"><img src="https://img.shields.io/badge/Project-Page-2ea44f?style=flat-square&logo=googlechrome&logoColor=white" alt="Project Page"></a>
<a href="https://huggingface.co/Charlie839242/StreamTAP3D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107?style=flat-square" alt="Model"></a>
<img src="https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10">
<img src="https://img.shields.io/badge/PyTorch-2.8-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch 2.8">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey?style=flat-square&logo=creativecommons&logoColor=white" alt="License: CC BY-NC 4.0"></a>

Zhuoyuan&nbsp;Li<sup>1\*</sup>, Jiahao&nbsp;Lu<sup>2\*</sup>, Andrea&nbsp;Emir&nbsp;Sevincel<sup>2</sup>, Yanzhe&nbsp;Liang<sup>1</sup>, Chengfeng&nbsp;Zhao<sup>2</sup>,<br>
Haiping&nbsp;Wang<sup>2</sup>, Yu&nbsp;Lu<sup>3&dagger;</sup>, Zijiao&nbsp;Zeng<sup>3&dagger;</sup>, Yuan&nbsp;Liu<sup>2&Dagger;</sup>, Bing&nbsp;Wang<sup>1&Dagger;</sup>

<sup>1</sup>The Hong Kong Polytechnic University &nbsp; <sup>2</sup>The Hong Kong University of Science and Technology<br>
<sup>3</sup>Tencent&nbsp;Games&nbsp;Motus

<sup>\*</sup>Equal contribution &nbsp; <sup>&dagger;</sup>Project lead &nbsp; <sup>&Dagger;</sup>Corresponding authors

<p>
  <a href="#-news">News</a> ·
  <a href="#-overview">Overview</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-download-weights">Weights</a> ·
  <a href="#-inference">Inference</a> ·
  <a href="#-evaluation">Evaluation</a> ·
  <a href="#-acknowledgements">Acknowledgements</a> ·
  <a href="#-citation">Citation</a> ·
  <a href="#-license">License</a>
</p>
</div>

<p align="center">
  <img src="assets/teaser.webp" width="100%" alt="StreamTAP3D">
</p>
<p align="center">
  <em>StreamTAP3D tracks query points from a monocular video stream, processing each frame as it arrives.
  Colored lines show 3D trajectories, and the wireframe shows the estimated camera.</em>
</p>

## 📢 News

- 🔥 **[2026-12-02]** Inference code, evaluation code, and model weights are released.
- **[2026-12-01]** Paper is available on [arXiv](https://arxiv.org/abs/2611.41415v1).

## 🔍 Overview

**StreamTAP3D** is a streaming 3D point tracker that tracks query points from a
**monocular RGB stream**, processing **each frame as it arrives** with zero lookahead and constant per-frame cost.
It uses [ABot-Recon](https://github.com/amap-cvlab/ABot-Recon) to estimate camera pose and depth online.

- ⚡ **Streaming**: each frame is processed as it arrives, with no access to future frames.
- 🧠 **Hybrid memory**: a short sliding window of recent track states captures local motion, while a per-track test-time-training fast-weight memory carries long-range context.
- 📈 **Constant per-frame cost**: memory size does not grow with video length, so arbitrarily long streams can be tracked.

<details>
<summary><b>Overview video</b> (click to expand, then click the image to play)</summary>

<br>

[![Overview of StreamTAP3D](https://img.youtube.com/vi/SMxdByjZ8P0/maxresdefault.jpg)](https://www.youtube.com/watch?v=SMxdByjZ8P0)

</details>

## 🔧 Installation

```bash
conda create -n streamtap3d python=3.10 -y
conda activate streamtap3d

# The code is tested on PyTorch 2.8.0 + CUDA 12.8
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128

# Dependencies
pip install -r requirement.txt
pip install --index-url https://pypi.org/simple flashinfer-python

# pointops2
cd third_party/pointops2 && python setup.py build_ext --inplace && cd -
```

<details>
<summary><b>Optional: build curope for ~7% faster inference</b></summary>

<br>

ABot-Recon includes curope, a CUDA implementation of 2D RoPE. The model runs without it and falls back to the PyTorch implementation with matching results. This repository does not include curope. To use it, fetch it from the ABot-Recon upstream and build it:

```bash
git clone --depth 1 https://github.com/amap-cvlab/ABot-Recon.git /tmp/ABot-Recon
cp -r /tmp/ABot-Recon/abot_recon/modeling/pi3/models/curope third_party/ABot-Recon/abot_recon/modeling/pi3/models/
cd third_party/ABot-Recon/abot_recon/modeling/pi3/models/curope
python setup.py build_ext --inplace
cd -
```

</details>

## 📦 Download weights

Weights are published at [Charlie839242/StreamTAP3D](https://huggingface.co/Charlie839242/StreamTAP3D).

```bash
hf download Charlie839242/StreamTAP3D tracker.pth abot_recon.safetensors --local-dir checkpoints
```

## 🚀 Inference

By default it tracks `assets/skating.mp4`, takes query points from the first-frame mask, and writes trajectories in world coordinates.

```bash
# Run on the default example
python infer.py

# Filter sky points from the rendered point cloud (downloads skyseg.onnx on the first run)
python infer.py --filter-sky

# Specify the input video, query mask, and output path
python infer.py --video assets/skating.mp4 --query-mask assets/skating_mask.png --output outputs/skating.mp4
```

## 📊 Evaluation

Download the WorldTrack dataset:

```bash
hf download Charlie839242/StreamTAP3D worldtrack.tar.gz --local-dir data
tar -xzf data/worldtrack.tar.gz -C data && rm data/worldtrack.tar.gz
```

Then do the eval:

```bash
# Evaluate all four subsets on 8 GPUs
torchrun --nproc_per_node=8 eval.py

# Evaluate a single subset on 1 GPU
torchrun --nproc_per_node=1 eval.py --datasets adt
```

## 📋 Checklist

| Component | Status |
| :-- | :-: |
| Inference code | ✅ Released |
| Evaluation code | ✅ Released |
| Model weights | ✅ Released |
| WorldTrack mini test set | ✅ Released |
| Rendering code | 🚧 Coming soon |

## 🙏 Acknowledgements

This project builds on the following open-source work. Thanks to their authors:

- [TAPIP3D](https://github.com/zbw001/TAPIP3D)
- [Track4World](https://github.com/TencentARC/Track4World)
- [CoTracker](https://github.com/facebookresearch/co-tracker)
- [ABot-Recon](https://github.com/amap-cvlab/ABot-Recon)
- [Pi3](https://github.com/yyfz/Pi3)
- [LingBot-Map](https://github.com/Robbyant/lingbot-map)

## 📝 Citation

If you find StreamTAP3D useful in your research, please cite:

```bibtex
@misc{li2026streamtap3dstreaming3dpoint,
      title={StreamTAP3D: Streaming 3D Point Tracking with Hybrid Memory},
      author={Zhuoyuan Li and Jiahao Lu and Andrea Emir Sevincel and Yanzhe Liang and Chengfeng Zhao and Haiping Wang and Yu Lu and Zijiao Zeng and Yuan Liu and Bing Wang},
      year={2026},
      eprint={2611.41415},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.41415},
}
```

## 📄 License

The code and model weights in this repository are released under the [CC BY-NC 4.0](LICENSE) license and may be used for non-commercial purposes only.

Third-party components keep their original licenses: TAPIP3D, ABot-Recon, and LingBot-Map are under Apache 2.0, Pi3 is under BSD 3-Clause, CoTracker is under CC BY-NC 4.0, and Track4World is under the Track4World license for academic use only.
