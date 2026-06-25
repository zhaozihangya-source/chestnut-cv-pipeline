# Chestnut CV Pipeline — SAM2 + YOLO Auto-Labeling & Detection

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00B8D9)
![SAM2](https://img.shields.io/badge/SAM_2-Meta_AI-1877F2)
![SAHI](https://img.shields.io/badge/SAHI-sliced_inference-6E56CF)
![License](https://img.shields.io/badge/License-MIT-3DA639)

> **TL;DR** — SAM2 自动标注 + 主动学习闭环把 ~500 张田间图的人工标注压到最低，YOLO11 检测 + SAHI 切片推理出结果。一条可复现的"数据 pipeline + 检测"流水线。

> An end-to-end computer-vision pipeline for detecting chestnut tree canopy/branches in
> real field photos. It combines **YOLO11** detection, **SAM2** pixel-level segmentation,
> an **active-learning auto-labeling loop**, and **SAHI** sliced inference for dense small
> objects — built to cut manual annotation to a minimum on a ~500-image field dataset.

**农业计算机视觉流水线**：用 YOLO 出框 → SAM2 像素级抠图 → 高置信度自动过标（主动学习闭环）→ mask 转 YOLO 多边形 → SAHI 切片推理检测密集小目标。目标是把人工标注量压到最低。

## Evidence status / 当前证据状态

This repo is intentionally honest about what is already reproducible and what still needs
formal evaluation. It is a pipeline and experiment scaffold first, not a claimed production
model.

| Item | Current status | Notes |
|---|---:|---|
| Field images processed | ~487 | Private field dataset; sample images only are included here. |
| Auto-label confidence gate | 0.85 | High-confidence outputs can be auto-passed; low-confidence cases go to human review. |
| Sample visual outputs | Included | See `assets/sample_input.jpg`, `assets/sam_mask.png`, `assets/sahi_detection.jpg`. |
| SAHI sliced inference | Included | `scripts/test_sahi.py` demonstrates dense/small-object inference. |
| train / val / test split | To be filled | Planned in `docs/experiment_report.md`; not claimed yet. |
| mAP / Precision / Recall / F1 | To be filled | Metrics are not published yet; this is the highest-priority next step. |
| Weights / full dataset | Not public | Excluded for field-data privacy and file size. |

See [`docs/experiment_report.md`](docs/experiment_report.md) for the evaluation protocol,
metric table, failure-case log, and next steps.

---

## Why / 项目背景

Labeling hundreds of cluttered field images by hand is slow. This pipeline uses SAM2 to do
the pixel work and a confidence gate to **only send the hard images to a human**, so most
images get labeled automatically. Runs locally on Apple Silicon (MPS / M4).

田间图片杂乱、人工逐张标注极慢。本流水线让 SAM2 干像素活、用置信度阈值**只把难图交给人**，
大部分图自动完成标注。全程本地跑在 Apple Silicon（MPS / M4）上。

## Pipeline / 流水线

```mermaid
flowchart LR
    A[Field images<br/>田间原图 ~487] --> B[YOLO11<br/>检测候选框]
    B --> C[SAM2<br/>框作prompt→像素mask]
    C --> D[mask → YOLO 多边形]
    A --> E[Confidence gate<br/>置信度≥0.85?]
    E -->|high / 高置信| F[Auto-pass 自动入训练集]
    E -->|low / 低置信| G[Human review<br/>YOLO+SAM2 辅助复核]
    D --> H[Train YOLO-seg<br/>分割模型训练]
    F --> H
    G --> H
    H --> I[SAHI sliced inference<br/>切片推理·密集小目标]
```

## Results / 效果

| Field input 原图 | SAM2 mask | SAHI detection 检测结果 |
|---|---|---|
| ![input](assets/sample_input.jpg) | ![mask](assets/sam_mask.png) | ![sahi](assets/sahi_detection.jpg) |

*SAHI tiles the high-res image into 320×320 patches so the model catches small/dense targets
that a single full-frame pass misses. / SAHI 把高清图切成 320×320 小块逐块推理，召回整图直推会漏的密集小目标。*

## Scripts / 脚本说明

| File | What it does |
|---|---|
| `scripts/label_tool.py` | SAM2 batch labeling engine — turns field images into masks + JSON records. SAM2 批量打标主引擎。 |
| `scripts/yolo_sam_pipeline.py` | YOLO finds boxes → feeds them as box-prompts to SAM2 for pixel-precise masks. YOLO 出框喂给 SAM2 精修。 |
| `scripts/auto_pseudo_label.py` | Active-learning gate: auto-pass conf ≥ 0.85, route the rest to human review. 主动学习自动过标/分流。 |
| `scripts/agent_label_tool.py` | YOLO+SAM2 assisted relabeling for the "needs review" images. 难图人工复核辅助工具。 |
| `scripts/mask_to_yolo.py` | Convert SAM masks → YOLO polygon (segmentation) labels, with noise filtering. mask 转 YOLO 多边形标签。 |
| `scripts/match_images.py` | Organize images/labels into the YOLO train layout. 整理成 YOLO 训练目录结构。 |
| `scripts/prepare_yolo_eval_dataset.py` | Freeze train/val/test splits, write `data.yaml`, and generate evaluation evidence files before mAP/F1 reporting. 冻结数据划分并生成评估前置证据。 |
| `scripts/test_sahi.py` | SAHI sliced inference for dense small-object detection. SAHI 切片推理。 |

## Tech stack / 技术栈

`Python` · `PyTorch (MPS)` · `Ultralytics YOLO11` · `SAM 2` · `SAHI` · `OpenCV` · `NumPy`

## Quickstart / 快速开始

```bash
pip install -r requirements.txt
# SAM 2 安装见 https://github.com/facebookresearch/segment-anything-2
# 下载 SAM2 权重到 checkpoints/，准备 YOLO 权重，调整各脚本顶部「配置区」的路径

python scripts/label_tool.py          # 1) SAM2 批量打标
python scripts/mask_to_yolo.py        # 2) mask → YOLO 标签
python scripts/auto_pseudo_label.py   # 3) 自动过标 / 人工分流
python scripts/prepare_yolo_eval_dataset.py --images /path/to/images --labels /path/to/labels --output eval_dataset
python scripts/test_sahi.py           # 5) SAHI 切片推理验证
```

Metrics should only be reported after a frozen split exists and `yolo val` logs are saved.
Do not fill the mAP/F1 table from sample images or pseudo labels alone.

> Each script has a clearly marked config block at the top (paths, thresholds, device).
> 每个脚本顶部都有「配置区」，集中放路径/阈值/设备。

## Notes / 说明

- **Dataset & model weights are not included** (size + field data privacy). The 3 sample
  images here are for illustration only. 数据集与模型权重未包含（体积+数据隐私），仅放 3 张样例图。
- **SAM 2** is © Meta AI, used here as a dependency under its own license. This repo only
  contains my own pipeline/tooling code. 本仓库仅含我自己的流水线代码；SAM 2 版权归 Meta，按其许可证使用。

## Author

**Zhao Zihang / 赵梓航** — agricultural CV · AIGC · automation.
Master's in Agricultural Engineering & Information Technology.

---

*Built and tested on macOS (Apple Silicon, MPS).*
