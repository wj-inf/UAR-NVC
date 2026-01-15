# UAR-NVC: A Unified AutoRegressive Framework for Memory-Efficient Neural Video Compression

[![TCSVT](https://img.shields.io/badge/TCSVT-2025-blue.svg)](https://ieeexplore.ieee.org/document/11142881/)
[![arXiv](https://img.shields.io/badge/arXiv-2503.02733-b31b1b.svg)](https://arxiv.org/abs/2503.02733)
[![Project Page](https://img.shields.io/badge/Project-Page-green.svg)](https://wj-inf.github.io/UAR-NVC-page/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.1-EE4C2C.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-76B900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTCSVT.2025.3603282-blue)](https://doi.org/10.1109/TCSVT.2025.3603282)

**Official PyTorch Implementation**

> **UAR-NVC: A Unified AutoRegressive Framework for Memory-Efficient Neural Video Compression**<br>
> [Jia Wang](https://github.com/wj-inf), Xinfeng Zhang, Gai Zhang, Jun Zhu, Lv Tang, Li Zhang<br>
> *IEEE Transactions on Circuits and Systems for Video Technology (TCSVT), 2025*<br>
> DOI: [10.1109/TCSVT.2025.3603282](https://doi.org/10.1109/TCSVT.2025.3603282)

---

## 📋 Overview

UAR-NVC is a **unified autoregressive framework** that integrates timeline-based and INR-based (Implicit Neural Representation) neural video compression paradigms. Our framework addresses the memory consumption challenge in INR-based video compression while maintaining high compression efficiency.

**Published in IEEE TCSVT 2025** | **Keywords**: Video compression framework, Implicit neural representation, Autoregressive model, Practical video compression, Rate-distortion optimization

### Abstract

Implicit Neural Representations (INRs) have demonstrated significant potential in video compression by representing videos as neural networks. However, as the number of frames increases, the memory consumption for training and inference increases substantially, posing challenges in resource-constrained scenarios. To address this issue, we propose UAR-NVC, a **Unified AutoRegressive framework** that integrates timeline-based and INR-based neural video compression under a unified autoregressive paradigm. Our framework partitions videos into several clips and processes each clip using a different INR model instance, leveraging the advantages of both compression frameworks while allowing seamless adaptation to either form.

We introduce two novel modules:
1. **Interpolation-based Initialization (II)**: Improves model initialization efficiency by utilizing information from INR models trained on previous clips
2. **Residual Quantization and Entropy Constraint (RQEC)**: Dynamically balances restoration quality and newly introduced information

Extensive experiments demonstrate that UAR-NVC achieves state-of-the-art performance while significantly reducing memory consumption.

### Key Features

- 🎯 **Unified Framework**: Seamlessly integrates timeline-based and INR-based compression under a unified autoregressive paradigm
- 💾 **Memory Efficient**: Partitions videos into clips and processes each with a separate INR model, significantly reducing memory footprint
- 🚀 **Two Novel Modules**:
  - **Interpolation-based Initialization (II)**: Improves model initialization by leveraging information from previous INR models
  - **Residual Quantization and Entropy Constraint (RQEC)**: Dynamically balances restoration quality and compression rate
- 📊 **Multiple Model Support**: Implements NeRV, ENeRV, HNeRV, and HiNeRV architectures
- ⚡ **Flexible Configuration**: Supports various GOP sizes, quantization modes, and model sizes

---

## 🏗️ Architecture

UAR-NVC partitions videos into several clips and processes each clip using a different INR model instance. This approach:
- Reduces memory consumption during training and inference
- Leverages temporal redundancy through autoregressive initialization
- Enables adaptive compression strategies via residual encoding

**Supported Models:**
- **NeRV**: Neural Representations for Videos
- **ENeRV**: Enhanced NeRV with Transformer modules
- **HNeRV**: Hierarchical NeRV variant
- **HiNeRV**: Advanced hierarchical model with multi-level grid encoding

---

## 🚀 Quick Start

### Minimal Example

Here's a minimal example to get started with UAR-NVC:

```bash
# 1. Clone and setup
git clone https://github.com/wj-inf/UAR-NVC.git
cd UAR-NVC
conda env create -f environment.yml
conda activate torch2

# 2. Prepare your video dataset (convert video to frames)
# Organize frames in: ./data/YourVideo/*.png

# 3. Train a compact model (0.6MB, GOP=30)
python main.py \
    --model_name HiNeRV \
    --modelsize 0.6 \
    --gop 30 \
    --dataset YourVideo \
    --data_path ./data/YourVideo

# 4. Test/Decode the trained model
python main.py \
    --is_train False \
    --checkpoint train_result/YourVideo-HiNeRV-*/best_model.pth
```

The compressed video will be saved in the output directory with metrics (PSNR, MS-SSIM, BPP) logged.

---

## 🛠️ Installation

### Prerequisites

- Python 3.12+
- CUDA 11.8+ (for GPU acceleration)
- PyTorch 2.2.1+

### Setup Environment

1. **Clone the repository**
```bash
git clone https://github.com/wj-inf/UAR-NVC.git
cd UAR-NVC
```

2. **Create conda environment**
```bash
conda env create -f environment.yml
conda activate torch2
```

Or install dependencies manually:
```bash
pip install torch==2.2.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install accelerate==0.28.0 deepspeed==0.14.0
pip install compressai torchac constriction dahuffman
pip install pytorch-msssim timm einops
pip install av decord opencv-python pytorchvideo
pip install tensorboard yacs easydict tqdm
```

---

## 📂 Dataset Preparation

### Supported Datasets

The framework supports standard video compression benchmarks:

- **UVG Dataset** (1920×1080):
  - HoneyBee, Bosphorus, Beauty, YachtRide, Jockey, ReadySetGo

- **VVC ClassB Dataset**:
  - BasketballDrive, BQTerrace, Cactus, MarketPlace, RitualDance

### Directory Structure

Organize your dataset as follows:
```
data/
├── UVG/1920x1080/
│   ├── HoneyBee/
│   │   ├── 0001.png
│   │   ├── 0002.png
│   │   └── ...
│   └── Bosphorus/
│       └── ...
└── VVC_ClassB500/
    ├── BasketballDrive/
    │   ├── 0001.png
    │   └── ...
    └── BQTerrace/
        └── ...
```

---

## 🚀 Usage

### Quick Start

#### Training

Train a HiNeRV model on BasketballDrive dataset:

```bash
python main.py \
    --model_name HiNeRV \
    --modelsize 1.8 \
    --gop 30 \
    --dataset BasketballDrive \
    --data_path ./data/VVC_ClassB500/BasketballDrive \
    --epochs 15 \
    --local_epochs 10 \
    --lr 0.005 \
    --init_type 2 \
    --ref_compress True \
    --q_mode QEC \
    --base_dir train_result_HiNeRV
```

#### Testing (Decoding)

Decode a trained model:

```bash
python main.py \
    --is_train False \
    --checkpoint train_result_HiNeRV/checkpoint_path \
    --model_name HiNeRV \
    --modelsize 1.8 \
    --gop 30
```

### Configuration

#### Model Selection

Modify `main.py` to select different models:

```python
# HiNeRV (Default - Recommended)
model_name = 'HiNeRV'
base_cfg   = './config/base_cfg_hinerv.yaml'
config     = './config/cfg_hinerv.yaml'

# NeRV
# model_name = 'NeRV'
# base_cfg   = './config/base_cfg_nerv.yaml'
# config     = './config/cfg_nerv.yaml'

# ENeRV
# model_name = 'ENeRV'
# base_cfg   = './config/base_cfg_enerv.yaml'
# config     = './config/cfg_enerv.yaml'

# HNeRV
# model_name = 'HNeRV'
# base_cfg   = './config/base_cfg_hnerv.yaml'
# config     = './config/cfg_hnerv.yaml'
```

#### Key Parameters

| Parameter | Description | Options/Range |
|-----------|-------------|---------------|
| `--model_name` | Model architecture | `NeRV`, `ENeRV`, `HNeRV`, `HiNeRV` |
| `--modelsize` | Model size (MB) | 0.3, 0.6, 0.9, 1.8, 2.7, 3.0, 4.5, 6.0, 9.0 |
| `--gop` | Group of Pictures | 6, 30, 120 |
| `--init_type` | Initialization method | 0: no init, 1: autoregressive, 2: interpolation |
| `--ref_compress` | Enable residual encoding | `True`, `False` |
| `--q_mode` | Quantization mode | `PQ`, `QAT`, `QEC` |
| `--Lambda` | Rate-distortion trade-off | Auto-computed: `5.0 * modelsize / gop` |

#### Quantization Modes

- **PQ (Post Quantization)**: Quantize after training
- **QAT (Quantization-Aware Training)**: Train with quantization simulation
- **QEC (Quantization with Entropy Constraint)**: QAT + entropy regularization (Recommended)

---

## 📊 Results

### Performance Comparison

Our framework achieves state-of-the-art compression performance while maintaining low memory consumption.

**Example Results on UVG Dataset (GOP=30):**

| Model | Size (MB) | PSNR (dB) | MS-SSIM | BPP | Decoding FPS |
|-------|-----------|-----------|---------|-----|--------------|
| HiNeRV-0.6 | 0.6 | 36.2 | 0.975 | 0.083 | 145 |
| HiNeRV-1.8 | 1.8 | 38.5 | 0.982 | 0.166 | 128 |
| HiNeRV-3.0 | 3.0 | 39.8 | 0.986 | 0.250 | 115 |

*Note: Results are averaged across all UVG sequences at 1920×1080 resolution.*

### Rate-Distortion Curves

For detailed rate-distortion comparisons and visual quality examples, please refer to our [project page](https://wj-inf.github.io/UAR-NVC-page/).

---

## 📁 Project Structure

```
UAR-NVC/
├── main.py                     # Main entry point
├── environment.yml             # Conda environment
├── config/                     # Configuration files
│   ├── base_cfg_*.yaml        # Base configurations
│   └── cfg_*.yaml             # Model-specific configs
├── model/                      # Model implementations
│   ├── hinerv_models/         # HiNeRV architecture
│   ├── nerv_models/           # NeRV architecture
│   ├── enerv_models/          # ENeRV architecture
│   └── hnerv_models/          # HNeRV architecture
├── compression/                # Compression modules
│   ├── codec_utils.py         # Codec utilities
│   ├── quant_utils.py         # Quantization
│   ├── prune_utils.py         # Pruning
│   └── model_compress.py      # Model compression pipeline
└── util/                       # Utility functions
    ├── dataloader.py          # Dataset loading
    ├── train_model.py         # Training pipeline
    ├── test_model.py          # Testing pipeline
    ├── training.py            # Trainer class
    ├── metrics.py             # Evaluation metrics
    └── initialize_model.py    # Model initialization
```

---

## 🔬 Technical Details

### Interpolation-based Initialization (II)

The II module improves initialization efficiency by:
1. Computing frame-to-frame differences between adjacent clips
2. Performing weighted interpolation between random initialization and previous model parameters
3. Adaptively determining interpolation weights based on GOP gap

### Residual Quantization and Entropy Constraint (RQEC)

The RQEC module:
1. Encodes residuals between current and reference model parameters
2. Applies entropy-constrained quantization (6-bit default)
3. Uses arithmetic coding for bitstream compression
4. Balances rate-distortion through dynamic Lambda parameter

---

## 🎓 Citation

If you find our work useful in your research, please cite:

```bibtex
@ARTICLE{wang2025uarnvc,
  author={Wang, Jia and Zhang, Xinfeng and Zhang, Gai and Zhu, Jun and Tang, Lv and Zhang, Li},
  journal={IEEE Transactions on Circuits and Systems for Video Technology},
  title={UAR-NVC: A Unified AutoRegressive Framework for Memory-Efficient Neural Video Compression},
  year={2025},
  volume={},
  number={},
  pages={1-1},
  keywords={Videos;Video compression;Video coding;Standards;Image coding;Training;Adaptation models;Rate-distortion;Decoding;Correlation;Video compression framework;implicit neural representation;autoregressive model;practical video compression},
  doi={10.1109/TCSVT.2025.3603282}
}
```

**arXiv Preprint:**
```bibtex
@article{wang2025uarnvc_arxiv,
  title={UAR-NVC: A Unified AutoRegressive Framework for Memory-Efficient Neural Video Compression},
  author={Wang, Jia and Zhang, Xinfeng and Zhang, Gai and Zhu, Jun and Tang, Lv and Zhang, Li},
  journal={arXiv preprint arXiv:2503.02733},
  year={2025}
}
```

---

## 📖 References

### Paper Links
- **IEEE TCSVT**: [https://ieeexplore.ieee.org/document/11142881/](https://ieeexplore.ieee.org/document/11142881/)
- **arXiv**: [https://arxiv.org/abs/2503.02733](https://arxiv.org/abs/2503.02733)
- **DOI**: [10.1109/TCSVT.2025.3603282](https://doi.org/10.1109/TCSVT.2025.3603282)
- **Project Page**: [https://wj-inf.github.io/UAR-NVC-page/](https://wj-inf.github.io/UAR-NVC-page/)

### Related Works
This work builds upon and extends several important neural video compression methods:
- **NeRV** (CVPR 2022): Neural Representations for Videos
- **E-NeRV** (NeurIPS 2022): Enhanced NeRV with efficient representations
- **HNeRV** (CVPR 2023): Hierarchical NeRV for video compression

---

## 🙏 Acknowledgments

This work builds upon several excellent open-source projects:

- [NeRV](https://github.com/haochen-rye/NeRV): Neural Representations for Videos
- [E-NeRV](https://github.com/klieberman/enerv_exp): Enhanced NeRV with efficient representations
- [HNeRV](https://github.com/hmkx/HNeRV): Hierarchical NeRV for video compression
- [CompressAI](https://github.com/InterDigitalInc/CompressAI): PyTorch library for learned compression
- [Accelerate](https://github.com/huggingface/accelerate): Distributed training made easy

---

## ❓ FAQ

<details>
<summary><b>Q1: How do I prepare my video dataset?</b></summary>

Convert your video to PNG/JPG frames:
```bash
ffmpeg -i input.mp4 -vf fps=30 data/YourVideo/%04d.png
```
</details>

<details>
<summary><b>Q2: What GOP size should I use?</b></summary>

- **GOP=6**: Best for short clips or low-latency scenarios
- **GOP=30**: Recommended for most videos (balanced performance)
- **GOP=120**: For long videos with high temporal redundancy
</details>

<details>
<summary><b>Q3: Which model should I choose?</b></summary>

- **HiNeRV**: Best overall performance (recommended for most cases)
- **NeRV**: Fastest training and inference
- **ENeRV**: Good for high-quality requirements
- **HNeRV**: Balance between quality and speed
</details>

<details>
<summary><b>Q4: How to choose the model size?</b></summary>

Model size determines the compression rate:
- Small (0.3-0.9 MB): Low bitrate, faster encoding
- Medium (1.8-2.7 MB): Balanced quality-bitrate
- Large (3.0-9.0 MB): High quality, higher bitrate

Generally: `BPP ≈ model_size / (GOP × frame_pixels)`
</details>

<details>
<summary><b>Q5: What's the difference between PQ, QAT, and QEC?</b></summary>

- **PQ**: Fastest, quantize after training
- **QAT**: Better quality, trains with quantization awareness
- **QEC** (Recommended): Best rate-distortion, includes entropy constraint
</details>

<details>
<summary><b>Q6: How to reproduce paper results?</b></summary>

Use the configurations in `config/` directory with standard datasets (UVG/VVC ClassB). Example:
```bash
python main.py --model_name HiNeRV --modelsize 1.8 --gop 30 \
    --dataset BasketballDrive --q_mode QEC --init_type 2
```
</details>

<details>
<summary><b>Q7: Can I use this for real-time video compression?</b></summary>

UAR-NVC is optimized for storage/archival. For real-time scenarios:
- Use smaller models (0.3-0.6 MB)
- Set shorter GOP (6-12 frames)
- Consider GPU acceleration
- Decoding is generally faster than encoding
</details>

---

## 📧 Contact

For questions and suggestions, please:
- **GitHub Issues**: [https://github.com/wj-inf/UAR-NVC/issues](https://github.com/wj-inf/UAR-NVC/issues)
- **Project Page**: [https://wj-inf.github.io/UAR-NVC-page/](https://wj-inf.github.io/UAR-NVC-page/)
- **Email**: Contact the authors (see paper for details)

**Maintainer**: [Jia Wang](https://github.com/wj-inf)

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 🔄 Updates

- **[2025-01]** 🎉 Paper accepted by **IEEE TCSVT**!
- **[2025-03]** 📝 arXiv preprint released ([arXiv:2503.02733](https://arxiv.org/abs/2503.02733))
- **[2025-xx]** 💻 Official code released on GitHub
- **[2025-xx]** 🌐 Project page launched

---

## 🌟 Highlights

### Why UAR-NVC?

Traditional INR-based video compression methods face **memory bottlenecks** when encoding long videos. UAR-NVC solves this by:

1. **Clip-wise Processing**: Partitions videos into manageable clips
2. **Smart Initialization**: Uses II module to leverage temporal coherence
3. **Efficient Encoding**: RQEC module for optimal rate-distortion trade-off
4. **Practical Design**: Balances compression efficiency and computational cost

### Comparison with Existing Methods

| Method | Memory Efficient | Autoregressive | Unified Framework | Practical |
|--------|------------------|----------------|-------------------|-----------|
| Traditional NeRV | ❌ | ❌ | ❌ | ✅ |
| Timeline-based | ✅ | ✅ | ❌ | ⚠️ |
| **UAR-NVC (Ours)** | ✅ | ✅ | ✅ | ✅ |

---

**Star ⭐ this repository if you find it helpful!**

**Watch 👀 for updates and new features!**
