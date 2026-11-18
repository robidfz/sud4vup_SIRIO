import torch
from sklearn.metrics import multilabel_confusion_matrix

from analysis.base_model import BaseModel
from analysis.metrics import rates_from_counts


class Discriminator(BaseModel):
    """Classification of the segmented masks as bladder or other."""

    LABELS = {0: 'bladder', 1: 'other'}
    REPORT_COLUMNS = ["phase", "epoch", "loss", "overall_accuracy", "class", "accuracy", "specificity", "precision",
                      "recall", "f1_score", "num_epochs", "batch_size", "patience", "lr"]

    def __init__(self, num_classes, num_channels, config, device=None):
        super().__init__("discriminator", num_classes, num_channels, config, device)

    def _forward_batch(self, batch):
        inputs, labels = batch
        inputs = inputs.to(self.device)
        return self.model(inputs), labels.long().to(self.device), inputs.size(0)

    def _compute_metrics(self, phase, epoch, loss, overall_accuracy, y_true, y_pred, parameters):
        if not self.save_report:
            return
        # Explicit labels: a class missing from y_true and y_pred must not shift the matrices
        matrices = multilabel_confusion_matrix(y_true, y_pred, labels=list(self.LABELS))
        for class_name, matrix in zip(self.LABELS.values(), matrices):
            rates = rates_from_counts(tp=matrix[1, 1], tn=matrix[0, 0], fp=matrix[0, 1], fn=matrix[1, 0])
            row = {"phase": phase, "epoch": epoch, "loss": loss, "overall_accuracy": overall_accuracy,
                   "class": class_name, **rates}
            self._append_report(row | (parameters or {}))

    def predict_loader(self, loader):
        """Predict a loader already normalized by the Dataset.

        Return 0-based labels, 0-based predictions and the probability of class 0 (bladder).
        """
        self.model.eval()
        all_preds, all_labels, all_bladder_proba = [], [], []
        with torch.no_grad():
            for inputs, labels in loader:
                outputs = self.model(inputs.to(self.device))
                all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
                all_labels.extend(labels.tolist())
                all_bladder_proba.extend(torch.softmax(outputs, 1)[:, 0].cpu().tolist())
        return all_labels, all_preds, all_bladder_proba
