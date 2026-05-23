# Puffin Detecting Model

Puffin counting using YOLOv10-style object detection and custom training scripts.

## Overview

This repository contains training and validation code, example weights, and a small dataset layout for counting puffins (or other objects) using a YOLOv10-based model. The project includes utilities to check the dataset, run training stages, and review results saved under `runs/`.

## Key Features

- Lightweight YOLOv10-based model weights (`yolov10n.pt`) for quick experiments.
- Training and validation entrypoints: `train.py` and `validation.py`.
- Organized dataset layout compatible with YOLO text labels (`dataset/`).
- Training outputs and checkpoints stored in `runs/` (per-stage results and weights).
- Small helper script: `src/check_dataset.py` to validate dataset format.

## Repository Structure

- `train.py` — training entrypoint.
- `validation.py` — validation/evaluation script.
- `yolov10n.pt` — example/initial model weights.
- `dataset/` — dataset configuration and splits:
	- `data.yaml` — dataset config (paths, class names).
	- `train/`, `val/`, `test/` — images and `labels/` folders with YOLO-style `.txt` labels.
- `runs/` — outputs produced by training/validation/detection (contains `results.csv`, `weights/`, and other artifacts).
- `src/check_dataset.py` — dataset validation helper.
- `README.md` — this file.

## Dataset Format

The dataset uses the standard YOLO text label format: one `.txt` file per image with lines formatted as:

```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized (relative to image width/height). See `dataset/` for examples.

## Requirements

- Python 3.8+ recommended
- PyTorch and torchvision (compatible with your CUDA / CPU setup)
- Common packages: `opencv-python`, `numpy`, `tqdm`, `pyyaml`

Install typical dependencies using pip (adjust according to your environment):

```bash
pip install -r requirements.txt
```

## Quick Start

1. Prepare your dataset following the structure in `dataset/` and update `dataset/data.yaml`.
2. Train the model (example — check `train.py` for available options):

```bash
python train.py
```

3. Validate or evaluate using the produced weights (adjust path to your run):

```bash
python validation.py
```

4. After training, review outputs in `runs/` (per-stage folders contain `results.csv` and `weights/`).

## Results

Training runs are saved under `runs/` with subfolders like `train_stage_1/` and `train_stage_2/`. Each run typically contains:

- `args.yaml` — the arguments used for the run
- `results.csv` — training/validation metrics over epochs
- `weights/` — `best.pt` and `last.pt` model weights

## License

See the `LICENSE` file at the repository root for license details.

## Contact

If you have questions or want help adapting this repository to your dataset, open an issue or contact the maintainer.
