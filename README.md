# Shelf-Bench

Code for preprocessing the Shelf-Bench SAR scenes, training segmentation models, and evaluating ice shelf fronts. The [Shelf-Bench dataset and model weights](https://zenodo.org/records/20430768) are distributed separately from this Git repository.

## Install

```bash
git clone https://github.com/amymorgan01/Shelf-Bench.git
cd Shelf-Bench
# The pinned dependencies below were tested with Python 3.10.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The requirements file lists direct project dependencies. For an accelerator-specific PyTorch build, use the [official PyTorch installation guide](https://pytorch.org/get-started/locally/) for the pinned version before installing the other dependencies. `requirements-optional.txt` adds GeoPandas and PDF packages for extended analyses.

## Define your paths

Edit the two values under `paths:` in [`conf/config.yaml`](conf/config.yaml):

```yaml
paths:
  root_local: "/path/to/your/Shelf-Bench"  # this Git checkout
  root_gws: "/path/to/your/data-storage"   # parent of benchmark_data_CB
```

`paths.py` reads this configuration from the checkout. Its `ROOT_LOCAL` is the checkout containing `paths.py`; `ROOT_GWS` comes from `paths.root_gws`. Python scripts should build paths from these values. Other config paths, including `data.parent_dir`, model weights, and output directories, derive from the same two roots. You do not need a `/gws` mount: `root_gws` can be any writable local or network directory.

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

The tile ZIP files should contain `preprocessed_data/<split>/images/` and `preprocessed_data/<split>/masks/` paths. Extract them from `<root_gws>/benchmark_data_CB/Shelf-Bench/` to obtain the layout above. Extract the published Zenodo archive first if it contains a separate tile archive; avoid extracting the tiles repeatedly into another `train/` or `val/` directory.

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

Set `use_wandb: false` in `conf/config.yaml` if you do not use Weights & Biases. Hydra training options such as `model.name` and `training.batch_size` can also be overridden on the command line. Edit `conf/config.yaml` before changing the data roots, so scripts that import `paths.py` use the same locations. Set `WANDB_PROJECT` to an existing project name when resuming an earlier sweep. Submit the included Slurm scripts from the repository root because their output paths are relative to the submission directory. The MDE evaluation code reads checkpoint locations from the relative-path CSV above.
