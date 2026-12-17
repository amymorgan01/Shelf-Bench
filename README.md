# Shelf-Bench 🇦🇶

![Map of Antarctic ice shelves showing Shelf-Bench training and test scene locations](Figures/antarctica_dataset_fig.png)

*Shelf-Bench training and test scenes from Envisat, ERS, and Sentinel-1.*

This repository contains code to preprocess SAR scenes, train segmentation models, and evaluate ice shelf fronts. [Download the dataset and model weights from Zenodo](https://zenodo.org/records/20430768).

## Install

```bash
git clone https://github.com/amymorgan01/Shelf-Bench.git
cd Shelf-Bench
# Python 3.10 latest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Define your paths

Edit the two values under `paths:` in [`conf/config.yaml`](conf/config.yaml):

```yaml
paths:
  root_local: "/path/to/your/Shelf-Bench"  # this Git checkout
  root_gws: "/path/to/your/data-storage"   # parent of benchmark_data_CB
```

`paths.py` reads this configuration from the checkout. Its `ROOT_LOCAL` is the checkout containing `paths.py`; `ROOT_GWS` comes from `paths.root_gws`. Python scripts should build paths from these values. Other config paths, including `data.parent_dir`, model weights, and output directories, derive from the same two roots.

Arrange the downloaded data so these directories exist:

```text
<root_gws>/benchmark_data_CB/Shelf-Bench/
├── Envisat/                     # scene GeoTIFFs and masks
├── ERS/
├── Sentinel-1/
└── preprocessed_data/
    ├── train/{images,masks}/
    ├── val/{images,masks}/
    └── test/{images,masks}/
```


If you use the pretrained ViT or DinoV3 weights, put them in `<root_local>/models/` with the filenames specified by `conf/config.yaml`. To use the MDE sweep comparison, put the checkpoints at the relative `model_path` locations listed in [`conf/sweep_saved_models_table.csv`](conf/sweep_saved_models_table.csv), beneath `<root_gws>`.

## Run

From the repository root, after adjusting the paths, run preprocessing only if you are starting from scene GeoTIFFs rather than the downloaded PNG tiles:

```bash
python data_preprocessing.py
```

Then train a model:

```bash
python continuous_train.py model.name=Unet
```

Set `use_wandb: false` in `conf/config.yaml` if you do not use Weights & Biases. Hydra training options such as `model.name` and `training.batch_size` can also be overridden on the command line. Edit `conf/config.yaml` before changing the data roots, so scripts that import `paths.py` use the same locations. Set `WANDB_PROJECT` to an existing project name when resuming an earlier sweep.