"""Typed access to the values of an .ini configuration file."""
from configparser import ConfigParser

from utils.metaclasses import Singleton


def _text(value):
    return value


def _flag(value):
    return value == 'True'


MAIN_OPTIONS = [
    ('test_name', _text, None),
    ('srcfolder', _text, None),
    ('preprocessedfolder', _text, None),
    ('maskfolder', _text, None),
    ('picklefolder', _text, None),
    ('lablescsv', _text, None),
    ('codescsv', _text, None),
    ('split_file', _text, None),
    ('reportpath', _text, None),
    ('morphometric_features_csv', _text, None),
    ('test_ids_file', _text, 'data/test_ids.txt'),
    ('imagetype', _text, None),
]
SAM_OPTIONS = [
    ('sam_platform', _text, 'cpu'),
    ('points_per_side', int, 32),
    ('min_mask_quality', float, 0.8),
    ('min_mask_stability', float, 0.9),
    ('layers', int, 1),
    ('crop_n_points_downscale_factor', int, 2),
    ('min_mask_region_area', int, 50),
]
FILTER_OPTIONS = [
    ('min_iou', float, 0),
    ('max_iou', float, 1),
    ('min_stability', float, 0),
    ('max_stability', float, 1),
    ('min_percentage', float, 0),
    ('max_percentage', float, 100),
    ('min_pixels', float, 0),
    ('max_pixels', float, 100000),
]
CONTROL_OPTIONS = [
    ('save_images', _flag, 'True'),
    ('clean_images', _flag, 'True'),
    ('clean_pickles', _flag, 'True'),
]
AUGMENTATION_OPTIONS = [
    ('rotation_range', int, 0),
    ('flip_hor_probability', float, 0),
    ('flip_ver_probability', float, 0),
]
# Options shared by [classification] and [discriminator]; stored as <section>_<option>
MODEL_OPTIONS = [
    ('model_name', _text, 'resnet18'),
    ('optimizer_name', _text, 'SGD'),
    ('pretrained', _flag, 'True'),
    ('split_option', _text, None),
    ('test_split', float, 0.2),
    ('num_epochs', int, 100),
    ('learning_rate', float, 1e-4),
    ('batch_size', int, 32),
    ('preprocessing', _text, ''),
    ('delta', float, 0.0),
    ('patience', int, 5),
    ('lr_min', float, 1e-5),
    ('lr_max', float, 1e-2),
    ('patience_min', int, 3),
    ('patience_max', int, 5),
    ('batch_size_min', int, 8),
    ('batch_size_max', int, 16),
    ('optuna_trials', int, 20),
]


class Configuration(metaclass=Singleton):
    def __init__(self, inifilename):
        self.board = {}
        self.load(inifilename)

    def get(self, key):
        return self.board.get(key)

    def put(self, key, value):
        self.board[key] = value

    @staticmethod
    def tolist(value):
        if not value:
            return value
        return [item.strip() for item in value.split(',')]

    def _put_options(self, section, options, prefix=''):
        for key, cast, default in options:
            value = section.get(key, default)
            self.put(prefix + key, value if value is None else cast(value))

    def load(self, inifile):
        reader = ConfigParser()
        reader.read(inifile)

        main = reader['main']
        self._put_options(main, MAIN_OPTIONS)
        self.put('preprocessed_selection', main.get('preprocessedselection'))
        # predicted -> mask_label_predicted (filtered masks), segmentation -> label_segmentation
        self.put('features_label', main.get('features_label', 'predicted').strip().lower())
        # Empty or missing topic: notifications are disabled
        self.put('ntfy_topic', main.get('ntfy_topic', '').strip() or None)

        sam = reader['sam']
        self._put_options(sam, SAM_OPTIONS)
        sam_model = self.tolist(sam.get('sam_model'))
        self.put('sam_model', sam_model[0])
        self.put('sam_kind', sam_model[1] if len(sam_model) >= 2 else 'unknown')

        filters = reader['filters']
        self.put('filters', self.tolist(filters.get('filters', '')))
        self._put_options(filters, FILTER_OPTIONS)

        self._put_options(reader['control'], CONTROL_OPTIONS)
        self.put('label_csv', reader['labelling'].get('label_csv'))
        self._put_options(reader['augmentation'], AUGMENTATION_OPTIONS)

        classification = reader['classification']
        self._put_options(classification, MODEL_OPTIONS, 'classification_')
        self.put('classification_type', classification.get('type', 'classical'))
        self.put('classification_overlay_option', classification.get('overlay_option'))
        self.put('classification_model_path', classification.get('model_path', 'data/models/classification/'))

        discriminator = reader['discriminator']
        self._put_options(discriminator, MODEL_OPTIONS, 'discriminator_')
        self.put('discriminator_mask_filters', discriminator.get('mask_filters', 'True') == 'True')
        self.put('discriminator_model_path', discriminator.get('model_path', 'data/models/discriminator/'))
