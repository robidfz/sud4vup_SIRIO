from analysis.classification.base_classifier import BaseClassifier


class MultimodalClassifier(BaseClassifier):
    """PUV classification from images and morphometric features."""

    def _forward_batch(self, batch):
        images, morphometric_features, labels = batch
        images = images.to(self.device)
        outputs = self.model(images, morphometric_features.float().to(self.device))
        return outputs, labels.long().to(self.device), images.size(0)

    def predict(self, image_array, morphometric_features=None) -> tuple[int, float]:
        return self._classify(self._image_tensor(image_array), self._morphometric_tensor(morphometric_features))
