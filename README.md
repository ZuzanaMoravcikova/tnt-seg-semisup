# Semi-Supervised Segmentation of Tunneling Nanotubes Experiment

This repository provides a semi-supervised framework for segmenting tunneling nanotubes (TNTs) from multidimensional fluorescence microscopy data.
The package includes training and evaluation scripts to develop and assess the model.

---

## Acknowledgements

This project reuses and adapts components from the [CS2-Net](https://github.com/iMED-Lab/CS-Net) repository,
which is licensed under the MIT License (c) 2020 ineedzx, as well from the [UA-MT](https://github.com/yulequan/UA-MT) repository.

---

## Installation

### System requirements

- CUDA-enabled NVIDIA GPU  
- Python 3.10–3.13 with virtual environment support

### Setup

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv tnt_seg
   source tnt_seg/bin/activate   
   ```

2. **Install required packages**
   ```bash
   pip install -r requirements.txt
   ```
---

## Project structure
Project structure:
```text
tnt-seg-semisup/
  ├─ dataloaders/
  │    ├─ __init__.py
  │    └─ tnt_dataset.py
  │
  ├─ networks/
  │    ├─ __init__.py
  │    ├─ cs2_net.py
  │    └─ cs2_net_lightning.py
  │
  ├─ utils/
  │    ├─ __init__.py
  │    ├─ losses.py
  │    ├─ my_metrics.py
  │    ├─ ramps.py
  │    └─ transforms.py
  │
  ├─ train.py
  ├─ test.py
  ├─ requirements.txt
  ├─ .gitignore
  ├─ README.md
  └─ README_improved.md
```

## Data format 

The scripts expect a TNT dataset organized in a folder structure compatible with the `TNTDataModule`.
The expected layout is:

```text
<data_path>/
  01/
    t000.tif
    t001.tif
    ...
    t019.tif
  01_GT/
    SEG/
      mask000.tif
      mask017.tif
```

## Training

Training is performed with `train.py`, which wraps a 3D CS2-Net Lightning module and a TNT datamodule.

### Basic command

```bash
python train.py --data_path </path/to/dataset> --test_quadrant <i>
```

This will:

- load the TNT dataset from `--data_path`,
- reserve quadrant `i` for testing,
- create labeled + unlabeled patch samplers,
- train a Mean-Teacher 3D CS2Net model,
- log metrics to W&B,
- save best checkpoints under `--ckpt_path`.

## Evaluation

Evaluation can be run at the end of training (handled inside `train.py`) or separately using `test.py`.

### Basic evaluation command

```bash
python test.py   --data_path </path/to/data>   --ckpt_path  <path/to/checkpoints>   --checkpoint_folder val_jaccard   --run_name <name>   --test_quadrant <i>
```

What it does:

- Loads the TNT test split (or a specific quadrant).
- Resolves the checkpoint:
  - If `--run_name` is not `"auto"`: uses `<ckpt_path>/<checkpoint_folder>/<run_name>.ckpt`.
  - If `--run_name` is `"auto"`: automatically picks the newest `.ckpt` file in that folder.
- Runs `trainer.test(...)` and prints metrics to the console.
- Optionally saves example predictions.
