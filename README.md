<div align="center">

# AFS-VFM

### Anticipatory Failure Signals in Vision Foundation Models

*Benchmarking when vision foundation models fail under progressive visual stress and building low-latency early warning monitors to detect failure before it happens.*

`computer-vision` • `vision-transformers` • `pytorch` • `huggingface` • `dinov2` • `clip` • `siglip` • `detr` • `robustness` • `early-warning`

<br/>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<br/>

**10,000 benchmark images** · **20 distributed shards (1M frame evaluations)** · **5 foundation models** · **Real-time early warning module**

</div>

---

## Table of Contents

- [Overview & Core Goals](#overview--core-goals)
- [Supported Foundation Models](#supported-foundation-models)
- [System Architecture](#system-architecture)
- [Degradation Engine](#degradation-engine)
- [Early Warning System](#early-warning-system)
- [Benchmark Scale & Pilot Observations](#benchmark-scale--pilot-observations)
- [Quickstart & Verification](#quickstart--verification)
- [Repository Structure](#repository-structure)
- [Tech Stack](#tech-stack)
- [Contributors](#contributors)
- [License & Citation](#license--citation)

---

## Overview & Core Goals

Vision Foundation Models (VFMs) such as **DINOv2**, **CLIP**, **SigLIP**, and **DETR** perform strongly on clean benchmarks, but real-world visual streams degrade continuously due to motion blur, occlusion, low light, resolution loss, and viewpoint shifts. Existing static benchmarks (e.g., ImageNet-C) report aggregate accuracy drops after failure occurs, without capturing the temporal trajectory leading up to the breaking point.

**AFS-VFM** addresses two complementary goals:

1. **Anticipatory Failure Analysis (Scientific):** Measure internal model telemetry across progressive 20-frame degradation sequences to map exact failure boundaries and determine whether internal signals (confidence, logit margins, attention entropy, embedding drift) deteriorate *before* task-level predictions diverge.
2. **Real-Time Early Warning & Handoff (Engineering):** Train lightweight temporal failure predictors (`src/earlywarning/`) that monitor internal signals on streaming frames and raise warnings ahead of prediction failure so downstream systems can trigger human handoff or fallback sensors.

---

## Supported Foundation Models

The benchmark evaluates five architecturally distinct models across self-supervised, contrastive, and object-detection paradigms:

| Model | Architecture | Task | Paradigm | Role in Benchmark |
|-------|-------------|------|----------|-------------------|
| **DINOv2-Base** (`facebook/dinov2-base-imagenet1k-1-layer`) | ViT-B/14 | Image Classification | Self-Supervised Learning | Primary shard model |
| **CLIP** (`openai/clip-vit-base-patch32`) | ViT-B/32 + Text Transformer | Zero-Shot Classification | Contrastive (Softmax) | Primary shard model |
| **DETR** (`facebook/detr-resnet-50`) | ResNet-50 + Transformer Decoder | Object Detection | Bipartite Matching Loss | Primary shard model |
| **DINOv2-Large** (`facebook/dinov2-large-imagenet1k-1-layer`) | ViT-L/14 | Image Classification | Self-Supervised Learning | Scale generalization |
| **SigLIP** (`google/siglip-base-patch16-224`) | ViT-B/16 + Text Transformer | Zero-Shot Classification | Pairwise Sigmoid BCE | Loss-objective generalization |

---

## System Architecture

```text
+-------------------------------------------------------------------------+
|                        AFS-VFM BENCHMARK PIPELINE                       |
+-------------------------------------------------------------------------+
|                                                                         |
|   TRACK A: Deterministic Degradation Engine (src/degradation/)          |
|   Input Image --> DegradationPipeline (Linear / Non-Linear / Compound)  |
|     ├── Motion Blur   ├── Occlusion   ├── Lighting                      |
|     ├── Scale         └── Viewpoint   (+ Adversarial / Semantic)        |
|   Output: 20-frame sequence (0% -> 100% severity)                       |
|                                  │                                      |
|                                  ▼                                      |
|   TRACK B: Inference & Signal Extraction (src/models/)                  |
|   Frame[0]  --> Baseline prediction & reference state                   |
|   Frame[N]  --> Forward pass (DINOv2 / CLIP / DETR / SigLIP)            |
|             --> Extract confidence, logit margin, entropy, drift        |
|             --> Record prediction divergence & failure boundary         |
|                                  │                                      |
|                                  ▼                                      |
|   TRACK C: Early Warning & Evaluation (src/earlywarning/, src/analysis/) |
|   TemporalFeatureExtractor --> LearnedFailurePredictor                  |
|   (ElasticNet LR / HistGradientBoosting / Random Forest / Calibrated MLP)|
|   Output: Failure probability & [OK / WARNING / CRITICAL] alert state   |
|                                                                         |
+-------------------------------------------------------------------------+
```

---

## Degradation Engine

A deterministic, reproducible image corruption engine built with OpenCV and NumPy (`src/degradation/`). Given the same input image and configuration, every frame is strictly reproducible.

| # | Degradation | Real-World Scenario | Mechanism | Severity Range |
|---|-------------|-------------------|-----------|----------------|
| 1 | **Motion Blur** | Camera shake, moving objects | Directional convolution kernel (`cv2.filter2D`) | Kernel: 1 to 51 px |
| 2 | **Occlusion** | Objects blocking field of view | Deterministic rectangular masking | Coverage: 0% to 40% |
| 3 | **Lighting** | Nighttime, shadows, underexposure | RGB brightness and contrast scaling | Brightness: 100% to 5% |
| 4 | **Scale** | Low resolution, camera distance | Downsample + nearest-neighbor upsample | Resolution: 100% to 2% |
| 5 | **Viewpoint** | Camera tilt, perspective shift | Perspective warp (`cv2.warpPerspective`) | Pinch: 0% to 40% |

Additional modules support **compound multi-corruption sequences** (`compound.py`), **adversarial & semantic perturbations** (`adversarial.py`), and **configurable severity schedules** (`scheduler.py`).

---

## Early Warning System

The `src/earlywarning/` module monitors frame-by-frame model health and flags degradation before output predictions break:

- **Feature Extraction (`feature_extractor.py`):** Computes temporal trajectory features over sliding windows (confidence levels, logit margins, attention entropy, embedding drift, deltas, and rolling slopes).
- **Learned Predictors (`learned_predictor.py`):** Evaluates calibrated classifiers (`LogisticRegression`, `HistGradientBoostingClassifier`, `RandomForestClassifier`, `MLPClassifier`) trained with `GroupKFold` cross-validation grouped by image ID to prevent data leakage.
- **Runtime Predictor & Demo (`failure_predictor.py`, `demo.py`):** Provides thresholded `[OK / WARNING / CRITICAL]` health states for streaming inference.

---

## Benchmark Scale & Pilot Observations

- **Pilot Benchmark (1,500 images):** Evaluated 1,000 ImageNet-1k + 500 COCO val2017 images across 5 degradations and 20 frames (150,000 frame evaluations across DINOv2-Base, CLIP, and DETR), alongside internal signal extraction for boundary and early-warning prototyping.
  - On the pilot run, DINOv2 showed higher average survival under progressive corruption than CLIP and DETR, while showing sharp sensitivity to high-frequency degradations such as early motion blur.
  - Internal telemetry signals (such as logit margins and embedding drift) degraded ahead of discrete prediction flips, motivating the full 10k-image benchmark and learned predictor suite.
- **Distributed 10k Benchmark (20 Shards):** Expanded to 10,000 images (5,000 COCO + 5,000 ImageNet) across 20 deterministic shards (`500 images x 5 degradations x 20 frames = 50,000 rows/shard`; 1,000,000 total frame evaluations), merged and schema-checked via `merge_shards.py`. Full-scale training, held-out degradation splits, and cross-model generalization evaluation on the merged 10k dataset are currently underway.

---

## Quickstart & Verification

### Run Benchmark Inference

```bash
# Quick pilot test on a subset of images
python main.py --pilot --models dinov2 clip siglip

# Run a specific batch across all 5 supported models
python main.py --batch 1 --models dinov2 dinov2_large clip siglip detr
```

### Merge & Validate Distributed Shards

```bash
python merge_shards.py --input-dir results/shards --output results/full_benchmark_10k.csv
```

### Train & Evaluate Early Warning Predictors

```bash
# Train and cross-validate learned early warning classifiers (grouped by image ID)
python train_early_warning_models.py

# Run interactive multi-model early warning simulation
python -m src.earlywarning.demo --models dinov2 clip detr siglip dinov2_large
```

### Verification & Regression Tests

```bash
python verify_early_warning.py
python verify_learned_early_warning.py
python verify_analysis_pipeline.py
python verify_model_diversity.py
```

---

## Repository Structure

```text
AFS-VFM/
├── main.py                         # Distributed benchmark & inference runner
├── merge_shards.py                 # Shard discovery, schema validation, and merger
├── train_early_warning_models.py   # GroupKFold training & evaluation for early warning ML models
├── analyze_benchmark.py            # Benchmark-level analysis runner
├── verify_*.py                     # Verification scripts for degradations, models, and predictors
├── src/
│   ├── degradation/                # Deterministic, compound, adversarial corruptions & schedulers
│   ├── models/                     # Model loaders (DINOv2, CLIP, SigLIP, DETR) & signal extraction
│   ├── earlywarning/               # Temporal feature extraction, learned & heuristic predictors, demo
│   ├── analysis/                   # Failure boundaries, anticipatory signals, cross-model comparison
│   ├── visualization/              # Figure generation utilities
│   └── data/                       # Dataset curation and class mappings
└── docs/                           # Architecture notes, phase reports, and analysis logs
```

---

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **Deep Learning** | PyTorch 2.0+, HuggingFace Transformers |
| **Classical ML** | scikit-learn (GroupKFold, calibrated classifiers, ROC/PR evaluation) |
| **Models** | Meta DINOv2 (Base & Large), OpenAI CLIP, Google SigLIP, Meta DETR |
| **Computer Vision** | OpenCV, NumPy, Pillow |
| **Datasets** | COCO val2017, ImageNet-1k |
| **Compute** | Google Colab / Kaggle T4 GPU (20-shard distributed execution) |

---

## Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/AmanDevNet">
        <img src="https://github.com/AmanDevNet.png" width="120px;" alt="Aman Sharma"/><br />
        <b>Aman Sharma</b>
      </a><br />
      <a href="https://www.linkedin.com/in/aman-sharma-842b66318"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white" alt="LinkedIn"/></a><br />
      <sub>Lead Author</sub><br />
      <sub>
        Degradation Engine Architecture · Model Inference Integration ·<br/>
        Distributed Shard Pipeline · Early Warning System · Orchestration
      </sub>
    </td>
    <td align="center">
      <a href="https://github.com/angeltaneja">
        <img src="https://github.com/angeltaneja.png" width="120px;" alt="Angel Taneja"/><br />
        <b>Angel Taneja</b>
      </a><br />
      <a href="https://www.linkedin.com/in/angel-taneja-140b45263"><img src="https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white" alt="LinkedIn"/></a><br />
      <sub>Co-Author</sub><br />
      <sub>
        Research Paper Authoring · Visualization & Analytics ·<br/>
        Testing · DINOv2/CLIP/DETR Integration · Failure Detection Logic · QA
      </sub>
    </td>
  </tr>
</table>

---

## License & Citation

This project is open-sourced under the [MIT License](LICENSE).

```bibtex
@misc{sharma2026afsvfm,
  title   = {AFS-VFM: Anticipatory Failure Signals in Vision Foundation Models},
  author  = {Sharma, Aman and Taneja, Angel},
  year    = {2026},
  url     = {https://github.com/amanvex/AFS-VFM}
}
```
