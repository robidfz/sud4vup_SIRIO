import numpy as np

from analysis.loader import AbstractProcessor, SampleDataset, load_image_labels, load_morphometric_features
from segmentation.evaluator import predicted_bladder_masks


class ImageProcessor(AbstractProcessor):

    def __init__(self, conf, task):
        super().__init__(conf, task)
        self.overlay_option = self.configuration.get('classification_overlay_option')
        self.image_labels = None

    def _load_images_and_labels(self):
        self.image_labels = load_image_labels(self.configuration.get('codescsv'))
        self.manager.load_pickle()

    def load_dataset(self):
        """Predicted bladder masks of each image, with the morphometric features if the classifier is multimodal."""
        self._load_images_and_labels()
        multimodal = self.configuration.get("classification_type") == "multimodal"
        morphometric_df, morphometric_features = None, None
        if multimodal:
            if self.configuration.get('features_label') != 'predicted':
                print("WARNING: morphometric features extracted from label_segmentation, while the masks of the "
                      "classifier are the predicted ones (features_label != predicted)")
            features_csv = self.configuration.get('morphometric_features_csv')
            morphometric_df = load_morphometric_features(features_csv).drop(columns=["PUV"])
            morphometric_features = []

        images, labels, codes = [], [], []
        for image_name, image in self.manager.images.items():
            try:
                masks = predicted_bladder_masks(image['masks'])
                if not masks:
                    print(f"No predicted bladder mask for {image_name}")
                    continue
                if multimodal and image_name not in morphometric_df.index:
                    print(f"Missing morphometric features for {image_name}")
                    continue
                label = self.image_labels[image_name]
                image_processed = self.manager.overlay(self.overlay_option, image_name, masks)
                self.manager.save_overlay(image_name, masks)
                images.append(image_processed)
                labels.append(int(label))
                codes.append(image_name)
                if multimodal:
                    morphometric_features.append(morphometric_df.loc[image_name].to_numpy(dtype=np.float32))
            except Exception as error:
                print(f"Error on image {image_name}: {error}")
        self.dataset = SampleDataset(images, labels, codes, morphometric_features)

    def load_dataset_whole_images(self, channel):
        """Whole images, 'original' or 'preprocessed', without masks."""
        self._load_images_and_labels()
        codes = list(self.manager.images)
        images = [self.manager.whole_image(image_name, channel) for image_name in codes]
        labels = [int(self.image_labels[image_name]) for image_name in codes]
        self.dataset = SampleDataset(images, labels, codes)

    def load_dataset_morphometric(self):
        """Morphometric features and PUV target only, without images."""
        df = load_morphometric_features(self.configuration.get('morphometric_features_csv'))
        # Images without a bladder have empty rows: they are excluded, as the classifier does with their images
        empty = df.drop(columns=["PUV"]).isna().any(axis=1)
        if empty.any():
            print(f"Excluded {empty.sum()} images without morphometric features: {df.index[empty].tolist()}")
        df = df[~empty]
        morphometric_features = df.drop(columns=['PUV']).to_numpy(dtype=np.float32).tolist()
        self.dataset = SampleDataset(None, df['PUV'].astype(int).tolist(), df.index.tolist(), morphometric_features)
