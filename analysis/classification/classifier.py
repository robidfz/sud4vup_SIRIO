from analysis.classification.base_classifier import BaseClassifier


class Classifier(BaseClassifier):
    """PUV classification from images."""

    def _forward_batch(self, batch):
        images, labels = batch
        images = images.to(self.device)
        return self.model(images), labels.long().to(self.device), images.size(0)

    def predict(self, image_array, morphometric_features=None) -> tuple[int, float]:
        return self._classify(self._image_tensor(image_array))
