"""Command line entry point of the pipeline: python main.py <config.ini> <command>."""
import argparse
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from analysis.classification.classifier import Classifier
from analysis.classification.morphometric_classifier import MorphometricClassifier
from analysis.classification.image_loader import ImageProcessor
from analysis.classification.multimodal_classifier import MultimodalClassifier
from analysis.discriminator.discriminator import Discriminator
from analysis.discriminator.mask_loader import MaskProcessor
from analysis.loader import SampleDataset, load_image_labels, load_morphometric_features
from analysis.metrics import metrics_ci95, plot_confusion_matrix
from analysis.morphometric_features.features_extraction import FEATURE_CSV_COLUMNS, MaskFeatures
from core.core_model import State
from mask_labelling.db_extraction import LabelImporter
from mask_labelling.labeler import MaskLabeler
from preprocessing.preprocessing import Preprocessor
from segmentation.evaluator import predicted_bladder_masks
from segmentation.sam_segmentation import Segmenter
from utils.configuration import Configuration
from utils.utils import FileCleaner, send_ntfy_warning

PUV_LABELS = {1: 'PUV', 0: 'NO_PUV'}
CLASSIFIERS = {'classical': Classifier, 'multimodal': MultimodalClassifier, 'morphometric': MorphometricClassifier}
# Classifier type required by each experiment, named by the prefix of test_name
EXPERIMENT_TYPES = {
    'Exp_1': 'classical',  # whole original images
    'Exp_2': 'classical',  # whole preprocessed images
    'Exp_3': 'classical',  # predicted bladder masks
    'Exp_4': 'multimodal',  # predicted bladder masks + morphometric features
    'Exp_5': 'morphometric',  # morphometric features only (MLP)
}
WHOLE_IMAGE_EXPERIMENTS = {'Exp_1': 'original', 'Exp_2': 'preprocessed'}


def build(conf: Configuration):
    """Preprocess and segment the images without a pickle; all the SAM masks are kept in the pickles."""
    images = State(conf)
    topic = conf.get('ntfy_topic')
    preprocessor = Preprocessor(conf)
    segmenter = None
    for image_filename in images.get_base_images():
        image_name = os.path.basename(image_filename).split('.')[0]
        if images.check_pickle(image_name):
            continue
        segmenter = segmenter or Segmenter()
        for attempts_left in (1, 0):
            image = images.get_original(image_name)
            try:
                faint_image = preprocessor.execute(image, image_name)
                images.add_preprocessed(image_name, faint_image)
                images.add_masks(image_name, segmenter.mask_generation(faint_image))
                images.save_pickle(image_name)
                break
            except Exception as error:
                print(error)
                if attempts_left and isinstance(error, cv2.error):
                    send_ntfy_warning(topic, image_name, str(error))
                    images.set_original(image_name, image.convert("RGB"))
        images.remove(image_name)


def progress(conf: Configuration):
    MaskLabeler(conf).labeling_helper()


def clean(conf: Configuration):
    FileCleaner(conf).clean()


def extractFromDB(conf: Configuration):
    LabelImporter(conf).update_pickle()


def train_discriminator(conf: Configuration):
    torch.manual_seed(1)
    loader = MaskProcessor(conf, 'discriminator')
    loader.load_dataset()
    loader.data_preprocessing()
    discriminator = Discriminator(loader.dataset.get_num_classes(), loader.dataset.num_channels, conf)
    discriminator.mean, discriminator.std = loader.dataset.mean, loader.dataset.std
    discriminator.train(loader.train_loader, loader.val_loader, save_best=True)
    discriminator.test(loader.test_loader)


def test_discriminator(conf: Configuration):
    """Predict all the filtered masks, store the predictions in the pickles and evaluate the labelled ones."""
    discriminator = Discriminator(num_classes=len(Discriminator.LABELS), num_channels=1, config=conf)
    discriminator.load_checkpoint()
    # No split, same filter and labels of the training. Old checkpoints have no mean/std:
    # the Dataset computes them on the whole dataset, as in training
    loader = MaskProcessor(conf, 'discriminator')
    loader.load_dataset(mean=discriminator.mean, std=discriminator.std, keep_unlabeled=True)
    dataset = loader.dataset
    print(f"Normalization: mean={dataset.mean} std={dataset.std}")
    data_loader = DataLoader(dataset, batch_size=conf.get('discriminator_batch_size'), shuffle=False)
    y_true, y_pred, bladder_probabilities = discriminator.predict_loader(data_loader)

    # Pickles use the 1-based scale (1 bladder, 2 other); the bladder probability is the fallback of
    # features_extraction when no mask is predicted as bladder
    predictions = dict(zip(dataset.codes, zip(y_pred, bladder_probabilities)))
    for image_name, image in loader.manager.images.items():
        for mask in image.get('masks', []):
            code = f"{image_name}_{mask['id']}"
            if code in predictions:
                mask['mask_label_predicted'] = predictions[code][0] + 1
                mask['mask_bladder_proba'] = predictions[code][1]
            else:
                # Mask excluded by the filter: remove the predictions of previous runs
                mask.pop('mask_label_predicted', None)
                mask.pop('mask_bladder_proba', None)
        loader.manager.save_pickle(image_name)
        print(f"Pickle updated for image: {image_name}")

    labelled = [(true, pred) for true, pred in zip(y_true, y_pred) if true >= 0]
    print(f"Predicted masks: {len(y_pred)} - with a label: {len(labelled)}")
    if not labelled:
        print("No mask with label_segmentation: metrics not computed")
        return
    labelled_true, labelled_pred = zip(*labelled)
    discriminator._compute_metrics("clinical_validation", 0, 0, 0, list(labelled_true), list(labelled_pred), None)


def get_experiment(conf):
    """Return the experiment named by the prefix of test_name (e.g. Exp_1 or Exp_1_resnet18) and its classifier type.

    The type of [classification] must match the experiment, except for the morphometric one.
    """
    test_name = conf.get('test_name')
    match = re.match(r'(Exp_\d+)', test_name)
    if match is None or match.group(1) not in EXPERIMENT_TYPES:
        raise ValueError(f"Invalid test_name: {test_name} (allowed: {list(EXPERIMENT_TYPES)})")
    experiment = match.group(1)
    required_type = EXPERIMENT_TYPES[experiment]
    configured_type = conf.get('classification_type')
    if required_type != 'morphometric' and configured_type != required_type:
        raise ValueError(f"{experiment} requires type={required_type} in the [classification] section of the config, "
                         f"found type={configured_type}")
    return experiment, required_type


def train_classifier(loader, classifier_type, conf):
    """Tune, train and test a classifier; the metrics are saved in <reportpath>/classification."""
    loader.data_preprocessing()
    classifier = CLASSIFIERS[classifier_type](num_classes=loader.dataset.get_num_classes(),
                                              num_channels=loader.dataset.num_channels, config=conf)
    classifier.mean, classifier.std = loader.dataset.mean, loader.dataset.std
    classifier.tune(loader.train_loader, loader.val_loader)
    classifier.train_best(loader.train_loader, loader.val_loader)
    classifier.test(loader.test_loader)


def experiments(conf: Configuration):
    torch.manual_seed(1)
    experiment, classifier_type = get_experiment(conf)
    loader = ImageProcessor(conf, 'classification')
    if classifier_type == 'morphometric':
        loader.load_dataset_morphometric()
    elif experiment in WHOLE_IMAGE_EXPERIMENTS:
        loader.load_dataset_whole_images(WHOLE_IMAGE_EXPERIMENTS[experiment])
    else:
        loader.load_dataset()
    train_classifier(loader, classifier_type, conf)


def classification(conf: Configuration):
    torch.manual_seed(1)
    loader = ImageProcessor(conf, 'classification')
    loader.load_dataset()
    train_classifier(loader, conf.get('classification_type'), conf)


def load_test_ids(path):
    """IDs of the "test" group from a file with one ID per line followed by its group (e.g. "ID,test")."""
    split_df = pd.read_csv(path, sep=None, engine="python", header=None, names=["Record ID", "Group"], dtype=str)
    split_df = split_df.apply(lambda column: column.str.strip())
    return split_df[split_df['Group'].str.lower() == 'test']['Record ID'].tolist()


def prepare_test_samples(conf, image_manager, test_ids, morphometric_df, experiment, classifier_type):
    """Inputs of each test image, prepared as in ImageProcessor according to the experiment."""
    overlay_option = conf.get('classification_overlay_option')
    samples = []
    for image_name in test_ids:
        if classifier_type == 'morphometric':
            if image_name in morphometric_df.index and not morphometric_df.loc[image_name].isna().any():
                samples.append((image_name, None))
            else:
                print(f"WARNING: no morphometric features for {image_name}, image excluded")
            continue
        if image_name not in image_manager.images:
            continue
        if experiment in WHOLE_IMAGE_EXPERIMENTS:
            samples.append((image_name, image_manager.whole_image(image_name, WHOLE_IMAGE_EXPERIMENTS[experiment])))
            continue
        if classifier_type == 'multimodal' and image_name not in morphometric_df.index:
            print(f"WARNING: no morphometric features for {image_name}, image excluded")
            continue
        masks = predicted_bladder_masks(image_manager.images[image_name].get('masks', []))
        if not masks:
            print(f"WARNING: no predicted bladder mask for {image_name}, image excluded")
            continue
        image_manager.save_overlay(image_name, masks)
        samples.append((image_name, image_manager.overlay(overlay_option, image_name, masks)))
    return samples


def load_test_classifier(samples, classifier_type):
    """Classifier of the test, with the input channels of the samples and the weights of its checkpoint."""
    configuration = Configuration()
    first_image = samples[0][1]
    num_channels = 0 if first_image is None else (first_image.shape[2] if first_image.ndim == 3 else 1)
    classifier = CLASSIFIERS[classifier_type](num_classes=len(PUV_LABELS), num_channels=num_channels,
                                              config=configuration)
    classifier.load_checkpoint()
    # Old checkpoints have no mean/std: they are computed on the test images (approximation)
    if classifier_type != 'morphometric' and classifier.mean is None:
        test_dataset = SampleDataset([image for _, image in samples], [0] * len(samples))
        classifier.mean, classifier.std = test_dataset.mean, test_dataset.std
        print(f"WARNING: checkpoint without mean/std, computed on the test images: mean={classifier.mean} "
              f"std={classifier.std}. Train the model again to store them in the checkpoint")
    return classifier


def test_classification(conf: Configuration):
    """Predict the images of the "test" group with the trained classifier and report the results."""
    test_ids = load_test_ids(conf.get('test_ids_file'))
    torch.manual_seed(1)
    image_manager = State(conf)
    image_manager.load_pickle(set(test_ids))
    missing = [image_name for image_name in test_ids if image_name not in image_manager.images]
    if missing:
        print(f"WARNING: pickle not found for {len(missing)} IDs: {missing}")
    image_labels = load_image_labels(conf.get('codescsv'))
    morphometric_df = load_morphometric_features(conf.get('morphometric_features_csv')).drop(columns=["PUV"])
    test_name = conf.get('test_name')
    experiment, classifier_type = get_experiment(conf)

    samples = prepare_test_samples(conf, image_manager, test_ids, morphometric_df, experiment, classifier_type)
    if not samples:
        print("No image to predict: metrics not computed")
        return
    classifier = load_test_classifier(samples, classifier_type)

    y_true, y_pred, confidences, report_lines = [], [], [], []
    for image_name, image_processed in samples:
        true_label = int(image_labels[image_name])
        morphometric_features = None
        if classifier_type in ('multimodal', 'morphometric'):
            morphometric_features = morphometric_df.loc[image_name].to_numpy(dtype=np.float32)
        prediction, confidence = classifier.predict(image_processed, morphometric_features)
        y_pred.append(prediction)
        y_true.append(true_label)
        # Outcome with respect to the positive class PUV (1)
        outcome = ('T' if prediction == true_label else 'F') + ('P' if prediction == 1 else 'N')
        confidences.append((outcome, confidence))
        report_lines.append(f"{image_name}\t{outcome}\t{confidence:.4f}")
        print(f"Prediction for image: {image_name} -> pred {prediction} | true {true_label} | {outcome} "
              f"| confidence {confidence:.4f}")

    report_file = os.path.join(classifier.report_path, f"report_prediction_{test_name}.txt")
    with open(report_file, 'w') as file:
        file.write("code\toutcome\tconfidence\n")
        file.write("\n".join(report_lines) + "\n")
    print(f"Prediction report saved to {report_file}")
    # A similar confidence on wrong and correct predictions means that the model is poorly calibrated
    for outcome in ('TP', 'TN', 'FP', 'FN'):
        values = [value for name, value in confidences if name == outcome]
        if values:
            print(f"Mean confidence {outcome}: {np.mean(values):.4f} (n={len(values)})")

    print(f"Predicted images: {len(y_pred)} of {len(test_ids)} requested IDs")
    classifier._compute_metrics("clinical_validation", 0, 0, 0, y_true, y_pred, None)
    metrics_ci95(y_true, y_pred, os.path.join(classifier.report_path, f"{test_name}_metrics_CI95.csv"))
    plot_confusion_matrix(y_true, y_pred, PUV_LABELS,
                          os.path.join(classifier.report_path, f"{test_name}_confusion_matrix.png"))


def features_extraction(conf: Configuration):
    """Extract the bladder features of each image.

    features_label selects the masks: "segmentation" uses the manual labels with no filter, "predicted" the
    discriminator labels on the masks filtered as in its training.
    """
    image_manager = State(conf)
    image_manager.load_pickle()
    image_labels = load_image_labels(conf.get('codescsv'))
    label_attributes = {'segmentation': 'label_segmentation', 'predicted': 'mask_label_predicted'}
    features_label = conf.get('features_label')
    if features_label not in label_attributes:
        raise ValueError(f"Invalid features_label: {features_label} (allowed: {list(label_attributes)})")
    label_attribute = label_attributes[features_label]
    print(f"Features extracted from the masks with {label_attribute}")
    if label_attribute == 'mask_label_predicted' and not any(
            'mask_label_predicted' in mask
            for image in image_manager.images.values() for mask in image.get('masks', [])):
        raise ValueError("No mask with mask_label_predicted in the pickles: run test_discriminator first")

    rows, fallback_ids, no_bladder_ids = [], [], []
    for image_name, image in image_manager.images.items():
        extractor = MaskFeatures(image, label_attribute)
        features = extractor.compute_mask_features()
        if extractor.bladder_fallback:
            fallback_ids.append(image_name)
        if not features:
            no_bladder_ids.append(image_name)
        rows.append({**features, 'Record_ID': image_name, 'PUV': image_labels[image_name]})

    pd.DataFrame(rows, columns=FEATURE_CSV_COLUMNS).to_csv(conf.get('morphometric_features_csv'), index=False)
    if fallback_ids:
        print(f"WARNING: {len(fallback_ids)} images without a predicted bladder mask, "
              f"the mask with the highest bladder probability has been used: {fallback_ids}")
    if no_bladder_ids:
        print(f"WARNING: {len(no_bladder_ids)} images without features "
              f"(no bladder mask in {label_attribute}): {no_bladder_ids}")


def test_pipeline(conf: Configuration):
    build(conf)
    test_discriminator(conf)
    features_extraction(conf)
    test_classification(conf)


COMMANDS = {
    'build': build,
    'clean': clean,
    'progress': progress,
    'extractFromDB': extractFromDB,
    'train_discriminator': train_discriminator,
    'test_discriminator': test_discriminator,
    'classification': classification,
    'test_classification': test_classification,
    'features_extraction': features_extraction,
    'test_pipeline2': test_pipeline,
    'experiments': experiments,
}


def main():
    parser = argparse.ArgumentParser(description="SUD4VUP pipeline")
    parser.add_argument('config', type=Path, help="configuration file, absolute or relative to this folder")
    parser.add_argument('command', choices=COMMANDS)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else Path(__file__).resolve().parent / args.config
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    print("Using configuration file:", config_path)
    COMMANDS[args.command](Configuration(str(config_path)))


if __name__ == '__main__':
    main()
