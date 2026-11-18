"""Generate one configuration file for each combination of model and variant, with a README describing them."""
from pathlib import Path

MODELS = [
    ("D01", "resnext50"),
    ("D02", "convnext_small"),
    ("D03", "resnet18"),
    ("D04", "resnet152"),
    ("D05", "densenet121"),
    ("D06", "vgg16"),
    ("D07", "efficientnet_b0"),
]

# Variants: letter, optimizer and pretrained flag
VARIANTS = [
    ("A", "AdamW", "True"),
    ("B", "AdamW", "False"),
    ("C", "SGD", "True"),
    ("D", "SGD", "False")
]

# File with one ID per line followed by its group (e.g. "ID,test"): test_classification only uses the "test" IDs
TEST_IDS_FILE = "data/test_ids.txt"

CONFIG_TEMPLATE = """[main]
test_name: {test_name}
# Folder path with initial images
srcfolder: data/img

# Folder path for preprocessed images storage
preprocessedfolder: data/preprocessed
preprocessedselection: data/preprocessed_selection

# Folder path for masks storage
maskfolder: data/masks

# Folder path for pickles storage
picklefolder: data/dumps

# File path for CSV storage with labels assigned for each mask
lablescsv: data/segmented_images_lables.csv

# CSV path with list of patients
codescsv: data/codes.csv

# File path for CSV storage with performance of mask classifier
reportpath: data/report/

split_file:data/subject_split test_medici.txt
morphometric_features_csv:data/feature_extracted.csv
# Labels of the masks used for the morphometric features: predicted (mask_label_predicted of the discriminator, masks
# filtered as in the discriminator training) or segmentation (label_segmentation of the physicians)
features_label:predicted
# File with one ID per line followed by its group: test_classification only uses the "test" IDs
test_ids_file:{test_ids_file}

# Topic for notifications - left empty to disable server calls
ntfy_topic:

# Image type
imagetype: .png


[sam]
# SAM parameters
sam_model: data/models/sam_vit_h_4b8939.pth,vit_h
sam_platform: cpu
points_per_side: 64
min_mask_quality: 0.8
min_mask_stability: 0.9
layers: 1
crop_n_points_downscale_factor: 2
min_mask_region_area: 100


[filters]
# Mask filter parameters
filters: min_percentage, max_percentage
min_iou: 0.3
max_iou: 0.9
min_stability: 0.3
max_stability: 0.9
min_percentage: 0.2
max_percentage: 54
min_pixels: 3000
max_pixels: 150000


[labelling]
label_csv: data/segmented_images_lables.csv


[augmentation]
# Augmentation parameters
rotation_range: 90
flip_hor_probability: 0.60
flip_ver_probability: 0.75


[classification]
type=classical
model_name=vgg16
optimizer_name=AdamW
pretrained=True
overlay_option=concat_mask
split_option:load_split
test_split: 0.2
num_epochs: 100
batch_size: 8
learning_rate: 1e-4
preprocessing:augmentation
delta: 0.001
patience: 7
model_path: data/models/classification/
# Optuna search space
lr_min = 1e-5
lr_max = 1e-2
patience_min = 5
patience_max = 10
batch_size_min=8
batch_size_max=16
optuna_trials = 30


[discriminator]
split_option:random_split
mask_filters=True
model_name={model_name}
optimizer_name={optimizer_name}
pretrained={pretrained}
test_split: 0.2
num_epochs: 100
batch_size: 8
learning_rate: 1e-4
preprocessing: augmentation
delta: 0.001
patience: 15
model_path: data/models/discriminator/
# Optuna search space
lr_min = 1e-5
lr_max = 1e-2
patience_min = 10
patience_max = 20
batch_size_min=8
batch_size_max=8
optuna_trials = 20


[control]
save_images: True
clean_images: True
clean_pickles: True
"""


def generate_configs_and_readme(output_dir=Path(__file__).resolve().parent / "generated_configs"):
    output_dir.mkdir(parents=True, exist_ok=True)
    readme_lines = [
        "# Experiment configurations\n",
        "Generated configuration files and their hyperparameters.\n",
        "## Naming",
        "- **File name**: `config_{test_name}.ini`",
        "- **test_name**: model code and variant letter (e.g. `D01_A`)",
        "- **Variants**:",
        *(f"  - **{letter}**: optimizer = `{optimizer}`, pretrained = `{pretrained}`"
          for letter, optimizer, pretrained in VARIANTS),
        "\n## Configurations\n",
        "| File | `test_name` | `model_name` | `optimizer_name` | `pretrained` |",
        "|---|---|---|---|---|",
    ]

    for model_code, model_name in MODELS:
        for letter, optimizer_name, pretrained in VARIANTS:
            test_name = f"{model_code}_{letter}"
            filename = f"config_{test_name}.ini"
            (output_dir / filename).write_text(CONFIG_TEMPLATE.format(
                test_name=test_name,
                model_name=model_name,
                optimizer_name=optimizer_name,
                pretrained=pretrained,
                test_ids_file=TEST_IDS_FILE
            ), encoding="utf-8")
            readme_lines.append(
                f"| `{filename}` | `{test_name}` | `{model_name}` | `{optimizer_name}` | `{pretrained}` |")

    (output_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    print(f"Created {len(MODELS) * len(VARIANTS)} configuration files and a README in '{output_dir}'.")


if __name__ == "__main__":
    generate_configs_and_readme()
