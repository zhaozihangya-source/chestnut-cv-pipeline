# Experiment Report Scaffold

This report tracks the evidence needed to turn the project from a pipeline demo into a
recruiter- and interview-ready computer-vision experiment. It should be updated only with
results that can be reproduced from local data, scripts, screenshots, or logs.

## 1. Goal

Build a field-image data loop for chestnut canopy / branch visual perception:

1. Use YOLO to propose boxes.
2. Use SAM2 to produce pixel-level masks from box prompts.
3. Convert masks into YOLO polygon labels.
4. Auto-pass high-confidence samples and route hard cases to human review.
5. Validate detection on dense small targets with SAHI sliced inference.

## 2. Current Dataset Status

| Item | Value | Evidence / note |
|---|---:|---|
| Raw field images | ~487 | Private field dataset; not committed. |
| Public sample inputs | 1 | `assets/sample_input.jpg` |
| Public sample masks | 1 | `assets/sam_mask.png` |
| Public sample detections | 1 | `assets/sahi_detection.jpg` |
| Auto-pass threshold | 0.85 | Configured in the active-learning gate. |
| Full dataset release | No | Excluded for privacy and file-size reasons. |

## 3. Planned Train / Validation / Test Split

Do not publish final metrics until the split is frozen.

| Split | Planned ratio | Count | Purpose |
|---|---:|---:|---|
| train | 70% | TBD | Model fitting |
| val | 20% | TBD | Hyperparameter and threshold selection |
| test | 10% | TBD | Final held-out reporting |

Rules:

1. Keep visually similar burst images in the same split where possible.
2. Record blurry, overexposed, occluded, and dense-target images instead of silently dropping them.
3. Do not tune confidence thresholds on the test split.

## 4. Metric Table

Fill this table only after running validation or test evaluation.

| Model / setting | Split | imgsz | mAP50 | mAP50-95 | Precision | Recall | F1 | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| TBD | val | TBD | TBD | TBD | TBD | TBD | TBD | Baseline YOLO result |
| TBD | test | TBD | TBD | TBD | TBD | TBD | TBD | Final report only after split is frozen |

## 5. Annotation Workflow Evidence

| Step | Script | Output to check |
|---|---|---|
| SAM2 batch labeling | `scripts/label_tool.py` | masks and JSON records |
| YOLO boxes to SAM2 masks | `scripts/yolo_sam_pipeline.py` | image-level masks |
| Mask to YOLO polygon labels | `scripts/mask_to_yolo.py` | YOLO segmentation labels |
| Confidence-gated auto-pass | `scripts/auto_pseudo_label.py` | auto-pass / review queues |
| Human-assisted relabeling | `scripts/agent_label_tool.py` | corrected hard samples |
| SAHI sliced inference | `scripts/test_sahi.py` | dense-object detections |

## 6. Failure Case Log

Track failures explicitly. These examples are often more useful in interviews than a
single headline metric.

| Case type | Symptom | Likely cause | Next action |
|---|---|---|---|
| Occlusion | Branches/leaves hide the target boundary | Dense canopy structure | Add hard examples to review queue |
| Overexposure / shadow | Mask boundary becomes unstable | Outdoor lighting variation | Add illumination augmentation |
| Dense small targets | Full-frame inference misses small objects | Scale mismatch | Compare SAHI vs full-frame inference |
| Similar background texture | False positives on branches or ground | Low contrast / confusing texture | Add negative samples and error tags |

## 7. Reproducibility Checklist

Before citing results in a resume, each item should have a local or committed evidence file.

| Item | Status | Evidence |
|---|---|---|
| Environment install command | Present | `requirements.txt` |
| End-to-end script list | Present | README script table |
| Sample input/output images | Present | `assets/` |
| Frozen split file | Missing | TODO |
| Evaluation dataset prep command | Present | `scripts/prepare_yolo_eval_dataset.py` |
| Validation command | Partial | Generated in `dataset_summary.md` after running the prep script |
| Metric log | Missing | TODO |
| Failure-case screenshots | Partial | TODO: add more cases |
| README metric table updated | Started | README evidence status table |

## 8. Resume-Safe Wording

Current safe wording:

> Built a SAM2 + YOLO auto-labeling and detection pipeline for ~487 chestnut field images,
> including confidence-gated auto-pass / human-review routing and SAHI sliced inference for
> dense small targets.

Do not claim yet:

- Production deployment.
- Final mAP/F1 numbers.
- A complete autonomous obstacle-avoidance system.
- Public availability of the full dataset or model weights.

## 9. Next Actions

1. Put the private image directory and YOLO label directory back on the local machine.
2. Run `scripts/prepare_yolo_eval_dataset.py` to freeze train / val / test and write `data.yaml`.
3. Run baseline YOLO validation and save the console log / `runs/` output.
4. Fill mAP50, mAP50-95, Precision, Recall, and F1 from the saved log only.
5. Add 6-10 failure-case screenshots with short captions.
6. Update the resume only after the numbers are backed by logs.
