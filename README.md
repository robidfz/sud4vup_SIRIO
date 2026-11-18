# SUD4VUP – SIRIO

Pipeline for the automatic detection of **posterior urethral valves (PUV)** from medical images.
It segments each image with [SAM](https://github.com/facebookresearch/segment-anything), identifies the bladder masks
with a discriminator network and classifies each case as PUV or NO-PUV from images, masks and morphometric features of
the bladder.

## Pipeline

![Graphical abstract of the pipeline: adaptive image pre-processing, anatomy-aware segmentation and region identification, deep and morphometric feature extraction, hybrid classification](graphical_abstract.png)

The stages run through these commands:

```mermaid
flowchart LR
    A[Images] --> B[build<br/>preprocessing + SAM]
    B --> C[extractFromDB<br/>physicians' labels]
    C --> D[train_discriminator]
    D --> E[test_discriminator<br/>bladder predictions]
    E --> F[features_extraction<br/>morphometric features]
    F --> G[classification / experiments]
    G --> H[test_classification<br/>clinical validation]
```

1. **Preprocessing**: median and bilateral filters, each alone or followed by CLAHE or histogram equalization; the
   combination with the best quality metric (PSNR, RMS contrast and image quality index) is kept.
2. **Segmentation**: SAM generates the masks of the preprocessed image. All of them are stored in the pickles; the
   `[filters]` section is applied only when the masks are used.
3. **Mask discrimination**: a CNN classifies the filtered masks as `bladder` or `other`.
4. **Morphometric features**: eccentricity, height/width ratio, circularity and solidity of the bladder.
5. **Classification**: a CNN, optionally with CBAM attention and fused with the morphometric features, predicts PUV.
   Learning rate, patience and batch size are tuned with Optuna.

## Requirements

Python 3.12 and the packages of `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The SAM weights (`sam_vit_h_4b8939.pth`) must be downloaded separately. Models run on Apple MPS if available, otherwise
on the CPU; SAM runs on the device set by `sam_platform`.

## Data layout

Paths in the configuration files are relative to the working directory. Commands are expected to run from the **parent
folder of the repository**, which contains `data/`:

```text
<parent>/
├── sud4vup_SIRIO/                     # this repository
└── data/
    ├── img/                           # source images
    ├── preprocessed/                  # preprocessed images
    ├── preprocessed_selection/        # best preprocessing of each image
    ├── masks/                         # one overlay per mask (masks/concat_mask: selected bladder overlays)
    ├── dumps/                         # one pickle per image: images, masks, labels and predictions
    ├── models/
    │   ├── sam_vit_h_4b8939.pth
    │   ├── discriminator/             # <test_name>_best.pth
    │   └── classification/            # <test_name>_best.pth
    ├── report/
    │   ├── discriminator/
    │   └── classification/
    ├── codes.csv                      # images and PUV labels (Key;VUP)
    ├── segmented_images_lables.csv    # physicians' labels of the masks
    ├── subject_split.txt              # train/val/test group of each image
    ├── test_ids.txt                   # test group of the clinical validation
    └── feature_extracted.csv          # morphometric features
```

The split and test files contain one image per line followed by its group, e.g. `ID_1,train`.

## Usage

```bash
cd <parent>
python sud4vup_SIRIO/main.py <config.ini> <command>
```

A relative configuration path is resolved against the repository folder.

| Command | Description |
|---|---|
| `build` | Preprocess and segment the images without a pickle |
| `progress` | Label the masks interactively, resuming from the labels csv (`lablescsv`); labels are saved in the csv and in the pickles |
| `extractFromDB` | Copy the physicians' labels of the csv into the pickles |
| `train_discriminator` | Train and test the mask discriminator |
| `test_discriminator` | Predict the filtered masks, store the predictions in the pickles and evaluate the labelled ones |
| `features_extraction` | Extract the morphometric features of the bladder |
| `classification` | Tune, train and test the classifier on the predicted bladder masks |
| `experiments` | Tune, train and test the experiment named by `test_name` |
| `test_classification` | Predict the `test` group of `test_ids_file` with the trained classifier |
| `test_pipeline2` | Run `build`, `test_discriminator`, `features_extraction` and `test_classification` |
| `clean` | **Delete** the folders enabled in `[control]`: `clean_images` (masks and preprocessed images), `clean_pickles` (pickles) |

### Experiments

`experiments` and `test_classification` read the experiment from the prefix of `test_name`, which may have a suffix
(e.g. `Exp_1_densenet121`). `type` in `[classification]` must match it:

| Experiment | Input | `type` |
|---|---|---|
| `Exp_1` | Whole original images | `classical` |
| `Exp_2` | Whole preprocessed images | `classical` |
| `Exp_3` | Predicted bladder masks | `classical` |
| `Exp_4` | Predicted bladder masks and morphometric features | `multimodal` |
| `Exp_5` | Morphometric features only (MLP) | ignored |

### Configuration

| File | Purpose |
|---|---|
| `configuration.ini` | Base configuration |
| `configuration_experiments.ini` | Configuration of the experiments above |

Main sections: `[main]` paths, `[sam]` mask generation, `[filters]` mask filters (`min_`/`max_` of `pixels`, `percentage`, `iou` and
`stability`), `[augmentation]` class balancing,
`[classification]` and `[discriminator]` models, training and Optuna search space, `[control]` image saving and folders
deleted by `clean`.

Supported `model_name` values: `resnet18`, `resnet152`, `resnext50`, `densenet121`, `convnext_small`, `vgg16`,
`efficientnet_b0`, each also with the `_cbam` suffix. The `multimodal` type adds the fusion with the morphometric
features automatically.

To run a grid of discriminator configurations:

```bash
python sud4vup_SIRIO/conf_generation.py    # writes generated_configs/ and its README
python sud4vup_SIRIO/test_runner.py        # optional arguments: [config_folder] [command]
```

## Outputs

Files in `<reportpath>/classification` (or `discriminator`), named after `test_name`:

| File | Content |
|---|---|
| `<test_name>_report.csv` | Metrics per epoch and phase (`train`, `val`, `test`, `clinical_validation`); runs are appended |
| `report_prediction_<test_name>.txt` | Outcome (TP, TN, FP, FN) and confidence of each test image |
| `<test_name>_metrics_CI95.csv` | Metrics with 95% bootstrap confidence intervals |
| `<test_name>_confusion_matrix.png` | Confusion matrix |

Checkpoints also store the normalization statistics of the training set, used at inference.

## Maintenance scripts

| Script | Description |
|---|---|
| `restore_labelled_masks.py` | Restore labelled masks missing from the pickles by rebuilding them from their png, with a backup and `--dry-run` |
| `utils/dedup_masks.py` | Remove duplicated masks from the pickles. Make a backup first |

## Repository structure

```text
main.py                     command line entry point and pipeline commands
core/core_model.py          images, masks, pickles and overlays
preprocessing/              image preprocessing
segmentation/               SAM segmentation and mask filters
mask_labelling/             interactive labelling and label import
analysis/
├── base_model.py           model construction, training, checkpoints and Optuna tuning
├── loader.py               dataset, splits and class balancing
├── metrics.py              metrics, confidence intervals and confusion matrix
├── classification/         PUV classifiers and CNN/CBAM/fusion models
├── discriminator/          mask discriminator
└── morphometric_features/   bladder features
utils/                      configuration, conversions, notifications and cleaning
```

## Known limitations

- `test_classification`, `experiments` and `test_pipeline2` require a `test_name` starting with `Exp_<n>`.
- Only the torch seed is set: Python's `random` and Optuna are not seeded, so runs are not exactly reproducible.
