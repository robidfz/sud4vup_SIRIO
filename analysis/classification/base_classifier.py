"""Binary PUV classification, specialised by the subclasses according to their inputs."""
from abc import ABC, abstractmethod

import numpy as np
import torch

from analysis.base_model import BaseModel
from analysis.loader import image_transform
from analysis.metrics import binary_metrics


class BaseClassifier(BaseModel, ABC):
    REPORT_COLUMNS = ["phase", "epoch", "loss", "overall_accuracy", "accuracy", "specificity", "precision", "recall",
                      "f1_score", "num_epochs", "batch_size", "patience", "lr"]

    def __init__(self, num_classes, num_channels, config, device=None):
        super().__init__("classification", num_classes, num_channels, config, device)

    def _configured_model_name(self):
        model_name = self.config.get('classification_model_name')
        return "fusion_" + model_name if self.config.get('classification_type') == 'multimodal' else model_name

    def _compute_metrics(self, phase, epoch, loss, overall_accuracy, y_true, y_pred, parameters):
        if self.save_report:
            row = {"phase": phase, "epoch": epoch, "loss": loss, "overall_accuracy": overall_accuracy,
                   **binary_metrics(y_true, y_pred)}
            self._append_report(row | (parameters or {}))

    @abstractmethod
    def predict(self, image_array, morphometric_features=None) -> tuple[int, float]:
        """Return the predicted class and its confidence; every subclass accepts the same two inputs."""

    def _image_tensor(self, image_array):
        """Single-image batch, with the same normalization of the training Dataset."""
        if self.mean is None or self.std is None:
            raise ValueError("Normalization mean/std not set: load them from the checkpoint or set them before predict")
        return image_transform(self.mean, self.std)(image_array).unsqueeze(0).to(self.device)

    def _morphometric_tensor(self, morphometric_features):
        """Single-sample batch of morphometric features."""
        return torch.from_numpy(np.asarray(morphometric_features, dtype=np.float32)).reshape(1, -1).to(self.device)

    def _classify(self, *inputs) -> tuple[int, float]:
        """Predicted class and its softmax probability."""
        self.model.eval()
        with torch.no_grad():
            confidence, prediction = torch.max(torch.softmax(self.model(*inputs), dim=1), dim=1)
        return prediction.item(), confidence.item()
