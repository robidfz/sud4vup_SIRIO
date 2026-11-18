from analysis.classification.base_classifier import BaseClassifier
from analysis.classification.personalised_models.fusion_model import FusionModel


class MorphometricClassifier(BaseClassifier):
    """PUV classification from the morphometric features only, with the MLP of FusionModel and no CNN branch."""

    def _init_model(self):
        return FusionModel(backbone=None, cnn_feature_dim=0, num_classes=self.num_classes)

    def _forward_batch(self, batch):
        morphometric, labels = batch
        morphometric = morphometric.float().to(self.device)
        return self.model(None, morphometric), labels.long().to(self.device), morphometric.size(0)

    def predict(self, image_array, morphometric_features=None) -> tuple[int, float]:
        return self._classify(None, self._morphometric_tensor(morphometric_features))
