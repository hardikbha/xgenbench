# XGenBench: A Multi-Dimensional Benchmark for Explainable Generalized AI-Generated Image Detection

## Overview

**XGenBench** is the first benchmark that evaluates AI-generated image detectors across **5 dimensions**, not just binary detection accuracy. Existing benchmarks (GenImage, DF40) only measure "real vs fake" — we also measure spatial localization, artifact attribution, natural language explanation, and robustness.

**XGenDet** is our baseline detector that scores across all 5 dimensions using a single efficient architecture (1.2M trainable parameters on a frozen CLIP ViT-L/14 backbone).

## 5-Dimension Evaluation Framework

| Dimension | What it Measures | Metrics |
|-----------|-----------------|---------|
| **DETECT** | Is it Real or Fake? | AP, Accuracy, F1, AUC-ROC |
| **LOCATE** | Where are the artifacts? | IoU, Pixel-AP, Pointing Game |
| **ATTRIBUTE** | What type of artifacts? | MAE, Spearman correlation |
| **EXPLAIN** | Why is it fake? | ROUGE-L, GPT-4 Judge |
| **ROBUST** | Does it survive degradation? | AP retention under JPEG/blur/resize |

**Overall Score** = 0.25×Detect + 0.20×Locate + 0.20×Attribute + 0.20×Explain + 0.15×Robust

## Key Results

| Method | Detect | Locate | Attribute | Explain | Robust | Overall |
|--------|:------:|:------:|:---------:|:-------:|:------:|:-------:|
| **XGenDet-Lite** | **0.940** | **0.309** | **0.404** | **0.700** | TBD | **0.518** |
| GAPL | 0.914 | 0.000 | 0.000 | 0.000 | TBD | 0.229 |

XGenDet achieves **2.26× higher overall score** than GAPL by scoring across all dimensions.

## Architecture

XGenDet uses a two-stage architecture:

### Stage 1: Detection Backbone (~1.2M trainable params, ~20ms inference)
- **Frozen CLIP ViT-L/14** (304M params frozen) with LayerNorm tuning (~110K params)
- **8 Forgery Prompt Tokens** (VPT-Shallow) injected before the transformer
- **Dual-branch processing**: original + patch-shuffled images through shared backbone
- **128 Learnable Prototypes** organized into 6 semantic banks:
  - Texture (21 prototypes) — surface consistency
  - Edges (22) — boundary quality
  - Color (21) — distribution artifacts
  - Geometry (22) — structural coherence
  - Semantics (21) — content plausibility
  - Frequency (21) — spectral artifacts
- **Prototype-Guided Attention Decomposition (PGAD)**: 4-head cross-attention where prototypes query patch tokens → spatial attention maps + activation scores
- **3-Source Heatmap Fusion**: attention rollout + shuffle difference + prototype spatial maps → learned Conv2d fusion → 224×224 heatmap
- **Classification Head**: Binary (real/fake) + 4-way family (Real/GAN/Diffusion/AR) + temperature-calibrated confidence

### Stage 2: MLLM Explainability (planned)
- Qwen2.5-VL-7B-Instruct + LoRA (~8M params)
- Takes image + heatmap + structured Stage 1 evidence → natural language explanation
- Currently using Gemini 2.0 Flash API for annotation

### 3 Layers of Explainability
1. **WHERE** — Spatial heatmap (224×224) showing suspicious regions
2. **WHAT TYPE** — 6 attribute scores from prototype bank activations
3. **WHY** — Natural language forensic explanation

## Training Data

- **ID Generators (8)**: ADM, BigGAN, GLIDE, LDM, Midjourney, ProGAN, VQDM, Wukong
- **OOD Generators (12)**: CRN, CycleGAN, DALL-E, DeepFake, GauGAN, IMLE, SAN, SeeingDark, StarGAN, StyleGAN, StyleGAN2, WhichFaceIsReal
- **Total**: ~3.1M images from GenImage dataset

## Repository Structure

```
xgenbench/
├── models/                  # XGenDet model code
│   ├── xgendet.py          #   Full Stage 1 pipeline
│   ├── backbone.py         #   CLIP backbone with VPT
│   ├── prototype_module.py #   128 prototypes, 6 banks, PGAD
│   ├── heatmap_generator.py#   3-source heatmap fusion
│   └── classification_head.py # Binary + family classification
├── training/                # Training scripts
│   ├── train_stage1.py     #   Main training loop (with resume support)
│   └── losses.py           #   7-component loss function
├── data/                    # Dataset and augmentations
│   ├── dataset.py          #   RealFakeDataset with family labels
│   └── augmentations.py    #   JPEG compression, blur, normalization
├── configs/                 # YAML configs
│   ├── train_stage1.yaml   #   Stage 1 training config
│   └── eval.yaml           #   Evaluation config
├── scripts/                 # Utility scripts
│   ├── train.sh            #   PBS job script (50K samples)
│   ├── train_full.sh       #   PBS job script (full 3.1M)
│   ├── evaluate_5dim.py    #   5-dimension evaluation framework
│   ├── generate_eval_outputs.py # Generate heatmaps + predictions
│   ├── gemini_annotate.py  #   Gemini API annotation pipeline
│   └── run_gapl_baseline.py#   GAPL baseline inference
├── diagrams/                # Architecture diagrams (Mermaid)
│   ├── architecture_overview.mmd
│   ├── xgenbench_evaluation.mmd
│   ├── training_pipeline.mmd
│   └── view.html           #   Interactive diagram viewer
├── paper/                   # LaTeX paper (NeurIPS D&B 2026)
│   ├── main.tex
│   ├── references.bib
│   └── figures/             #   PDF vector diagrams
├── eval_outputs/            # Evaluation results
│   ├── final_comparison.json    # 5-dim XGenDet vs GAPL
│   ├── xgendet_predictions_enhanced.jsonl
│   ├── gapl_predictions.jsonl
│   ├── ground_truth.jsonl
│   └── sample_heatmaps/    #   Sample heatmap visualizations
└── annotations/             # Gemini-generated annotations
    └── gemini_210_formatted.jsonl
```

## Quick Start

### Training
```bash
# Stage 1 training (50K samples for quick iteration)
conda activate D3
python training/train_stage1.py --config configs/train_stage1.yaml --max_samples 50000 --epochs 5

# Full dataset training (3.1M images)
python training/train_stage1.py --config configs/train_stage1.yaml --epochs 3

# Resume from checkpoint
python training/train_stage1.py --config configs/train_stage1.yaml --resume checkpoints/xgendet_stage1/epoch_1.pth
```

### Evaluation
```bash
# Generate predictions + heatmaps
python scripts/generate_eval_outputs.py --checkpoint checkpoints/xgendet_stage1/best_model.pth

# Run 5-dimension evaluation
python scripts/evaluate_5dim.py \
    --predictions eval_outputs/xgendet_predictions_enhanced.jsonl \
    --ground_truth eval_outputs/ground_truth.jsonl \
    --annotations annotations/gemini_210_formatted.jsonl \
    --output eval_outputs/results.json

# Compare against baselines
python scripts/evaluate_5dim.py \
    --predictions eval_outputs/xgendet_predictions_enhanced.jsonl \
    --ground_truth eval_outputs/ground_truth.jsonl \
    --annotations annotations/gemini_210_formatted.jsonl \
    --compare eval_outputs/gapl_formatted.jsonl
```

## Publication Targets

1. **Paper 1 — XGenBench** (NeurIPS 2026 Datasets & Benchmarks, deadline May 7, 2026): Benchmark paper establishing the 5-dimension evaluation framework
2. **Paper 2 — XGenDet** (ECCV 2026 / IEEE TIFS): Full method paper with Stage 2 MLLM, VPT-Deep, comprehensive ablations

## Training Results (Stage 1 Lite — 50K samples/class)

| Epoch | Loss | OOD AP | OOD Acc |
|-------|------|--------|---------|
| 1 | 0.764 | 0.938 | 86.9% |
| **2** | **0.461** | **0.940** | **86.5%** |
| 3 | 0.378 | 0.922 | 81.2% |

Best per-generator OOD results (epoch 2): GauGAN 99.98%, IMLE 99.87%, CRN 99.67%, StyleGAN 99.71%, DALL-E 99.21%.
