"""Model construction, training loop, checkpoints and Optuna tuning shared by the classifiers and the discriminator."""
import copy
import os
from abc import ABC, abstractmethod

import optuna
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, RandomSampler
from torchvision import models

from analysis.classification.personalised_models.cbam_backbone import CBAMBackbone
from analysis.classification.personalised_models.fusion_model import FusionModel

RESNET_FAMILY = {
    'resnet18': models.resnet18,
    'resnet152': models.resnet152,
    'resnext50': models.resnext50_32x4d,
}
STANDARD_MODELS = {
    **RESNET_FAMILY,
    'densenet121': models.densenet121,
    'convnext_small': models.convnext_small,
    'vgg16': models.vgg16,
    'efficientnet_b0': models.efficientnet_b0,
}
# Name of the morphometric branch of FusionModel in the checkpoints saved before its renaming
LEGACY_BRANCH_PREFIX = 'geo_branch.'
MODEL_ALIASES = {'convenexts': 'convnext_small', 'convnexts': 'convnext_small', 'resnext-50': 'resnext50'}


class BaseModel(ABC):
    """Subclasses define the task through REPORT_COLUMNS, _forward_batch and _compute_metrics."""

    REPORT_COLUMNS = []

    def __init__(self, task, num_classes, num_channels, config, device=None):
        self.task = task
        self.config = config
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.device = device or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.scheduler = None
        # Normalization statistics of the training Dataset, stored in the checkpoint
        self.mean = None
        self.std = None

        self.model_name = self._configured_model_name()
        self.optimizer_name = config.get(f"{task}_optimizer_name")
        self.pretrained = config.get(f"{task}_pretrained")
        self.num_epochs = config.get(f"{task}_num_epochs")
        self.batch_size = config.get(f"{task}_batch_size")
        self.learning_rate = config.get(f"{task}_learning_rate")
        self.patience = config.get(f"{task}_patience")
        self.delta = config.get(f"{task}_delta")
        self.lr_min = config.get(f"{task}_lr_min")
        self.lr_max = config.get(f"{task}_lr_max")
        self.patience_min = config.get(f"{task}_patience_min")
        self.patience_max = config.get(f"{task}_patience_max")
        self.batch_size_min = config.get(f"{task}_batch_size_min")
        self.batch_size_max = config.get(f"{task}_batch_size_max")
        self.optuna_trials = config.get(f"{task}_optuna_trials")

        self.test_name = config.get("test_name")
        self.checkpoint_path = os.path.join(config.get(f"{task}_model_path"), f"{self.test_name}_best.pth")
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)

        self.report_path = os.path.join(config.get("reportpath"), task)
        os.makedirs(self.report_path, exist_ok=True)
        self.report_file = os.path.join(self.report_path, f"{self.test_name}_report.csv")
        self.save_report = True
        if os.path.exists(self.report_file):
            self.report = pd.read_csv(self.report_file, sep=';')
        else:
            self.report = pd.DataFrame(columns=self.REPORT_COLUMNS)

        self.model = self._init_model().to(self.device)

    def _configured_model_name(self):
        return self.config.get(f"{self.task}_model_name")

    # -------------------- Model --------------------

    def _build_standard_model(self, name, fusion):
        """torchvision model adapted to num_channels; with fusion its head is removed to expose the features."""
        model = STANDARD_MODELS[name](weights="DEFAULT" if self.pretrained else None)

        def head(feature_dim):
            return nn.Identity() if fusion else nn.Linear(feature_dim, self.num_classes)

        if name in RESNET_FAMILY:
            model.conv1 = nn.Conv2d(self.num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            feature_dim = model.fc.in_features
            model.fc = head(feature_dim)
        elif name == "densenet121":
            model.features.conv0 = nn.Conv2d(self.num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            feature_dim = model.classifier.in_features
            model.classifier = head(feature_dim)
        elif name == "convnext_small":
            model.features[0][0] = nn.Conv2d(self.num_channels, 96, kernel_size=4, stride=4)
            feature_dim = model.classifier[2].in_features
            model.classifier[2] = head(feature_dim)
        elif name == "vgg16":
            model.features[0] = nn.Conv2d(self.num_channels, 64, kernel_size=3, padding=1)
            feature_dim = model.classifier[6].in_features
            model.classifier[6] = head(feature_dim)
        else:  # efficientnet_b0: the fusion model drops its dropout along with the head
            model.features[0][0] = nn.Conv2d(self.num_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
            feature_dim = model.classifier[1].in_features
            if fusion:
                model.classifier = nn.Identity()
            else:
                model.classifier[1] = head(feature_dim)
        return model, feature_dim

    def _init_model(self):
        """Build a model named [fusion_]<backbone>[_cbam]."""
        fusion = self.model_name.startswith("fusion_")
        name = self.model_name.removeprefix("fusion_")
        name = MODEL_ALIASES.get(name, name)
        self.model_name = f"fusion_{name}" if fusion else name

        if name.endswith("_cbam"):
            model = CBAMBackbone(backbone=name.removesuffix("_cbam"), pretrained=self.pretrained,
                                 num_channels=self.num_channels, num_classes=None if fusion else self.num_classes)
            feature_dim = getattr(model, "out_features", None)
        elif name in STANDARD_MODELS:
            model, feature_dim = self._build_standard_model(name, fusion)
        else:
            raise ValueError(f"Unsupported model: '{self.model_name}'")
        return FusionModel(model, feature_dim, self.num_classes) if fusion else model

    def reset_model(self):
        self.model = self._init_model().to(self.device)
        self.optimizer = None

    def set_optimizer(self):
        if self.optimizer_name == 'SGD':
            self.optimizer = optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9)
        elif self.optimizer_name == 'AdamW':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-2)
        else:
            raise ValueError(f"Unsupported optimizer: '{self.optimizer_name}'")
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.num_epochs, eta_min=1e-6)

    # -------------------- Checkpoints --------------------

    def save_checkpoint(self):
        # Flush the MPS buffers, otherwise the checkpoint may be written only partially
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        # Atomic save: the checkpoint is replaced only once it has been written completely
        temporary_path = self.checkpoint_path + ".tmp"
        torch.save({
            "model_name": self.model_name,
            "num_classes": self.num_classes,
            "state_dict": self.model.state_dict(),
            "mean": self.mean,
            "std": self.std,
        }, temporary_path)
        os.replace(temporary_path, self.checkpoint_path)

    def load_checkpoint(self):
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict({
            "morphometric_branch." + key.removeprefix(LEGACY_BRANCH_PREFIX) if key.startswith(LEGACY_BRANCH_PREFIX)
            else key: value for key, value in checkpoint["state_dict"].items()
        })
        if checkpoint.get("mean") is not None:
            self.mean = checkpoint["mean"]
            self.std = checkpoint["std"]
        self.model.eval()

    # -------------------- Training --------------------

    @abstractmethod
    def _forward_batch(self, batch):
        """Return outputs, labels and batch size of a batch."""

    @abstractmethod
    def _compute_metrics(self, phase, epoch, loss, overall_accuracy, y_true, y_pred, parameters):
        """Compute the metrics of a phase and append them to the report."""

    def _append_report(self, row):
        self.report.loc[len(self.report)] = row
        self.report.to_csv(self.report_file, index=False, sep=";")

    def validate(self, loader):
        self.model.eval()
        running_loss, total = 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in loader:
                outputs, labels, batch_size = self._forward_batch(batch)
                running_loss += self.criterion(outputs, labels).item() * batch_size
                total += batch_size
                all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        return running_loss / total, accuracy_score(all_labels, all_preds), all_labels, all_preds

    def _train_epoch(self, train_loader):
        self.model.train()
        running_loss, correct, total = 0, 0, 0
        all_preds, all_labels = [], []
        for batch in train_loader:
            outputs, labels, batch_size = self._forward_batch(batch)
            loss = self.criterion(outputs, labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            preds = outputs.argmax(dim=1)
            running_loss += loss.item() * batch_size
            correct += (preds == labels).sum().item()
            total += batch_size
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        return running_loss / total, correct / total, all_labels, all_preds

    def train(self, train_loader, val_loader=None, save_best=True):
        """Train with early stopping on the validation loss and return the best loss, restoring its weights."""
        self.set_optimizer()
        best_val_loss = float("inf")
        best_weights = None
        epochs_no_improve = 0
        parameters = {
            "num_epochs": self.num_epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "lr": self.learning_rate,
        }

        for epoch in range(self.num_epochs):
            train_loss, train_acc, train_labels, train_preds = self._train_epoch(train_loader)
            self._compute_metrics("train", epoch, train_loss, train_acc, train_labels, train_preds, parameters)

            val_loss = train_loss
            if val_loader is not None:
                val_loss, val_acc, val_labels, val_preds = self.validate(val_loader)
                self._compute_metrics("val", epoch, val_loss, val_acc, val_labels, val_preds, parameters)
            self.scheduler.step()

            # An improvement requires the loss to decrease by at least delta
            if val_loss < best_val_loss - self.delta:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                epochs_no_improve = 0
                if save_best:
                    self.save_checkpoint()
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= self.patience:
                print(f"Early stopping at epoch {epoch}: no improvement for {self.patience} consecutive epochs")
                break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)
        return best_val_loss

    # -------------------- Optuna tuning --------------------

    def tune(self, train_loader, val_loader):
        self.save_report = False
        study = optuna.create_study(direction="minimize")
        study.optimize(lambda trial: self.objective(trial, train_loader, val_loader), n_trials=self.optuna_trials)
        self.best_params = study.best_params
        self.save_report = True
        return self.best_params

    def _with_current_batch_size(self, loader):
        """Same data and shuffling of a loader, with the batch size under evaluation."""
        shuffle = isinstance(loader.sampler, RandomSampler)
        return DataLoader(loader.dataset, batch_size=self.batch_size, shuffle=shuffle)

    def objective(self, trial, train_loader, val_loader):
        self.learning_rate = trial.suggest_float("lr", self.lr_min, self.lr_max, log=True)
        self.patience = trial.suggest_int("patience", self.patience_min, self.patience_max)
        self.batch_size = trial.suggest_int("batch_size", self.batch_size_min, self.batch_size_max, step=8)
        self.reset_model()
        return self.train(self._with_current_batch_size(train_loader), self._with_current_batch_size(val_loader),
                          save_best=False)

    def train_best(self, train_loader, val_loader=None):
        if not hasattr(self, "best_params"):
            raise ValueError("Run tune() first")
        self.batch_size = self.best_params["batch_size"]
        self.learning_rate = self.best_params["lr"]
        self.patience = self.best_params["patience"]
        # Restart from new weights, not from those of the last Optuna trial
        self.reset_model()
        if val_loader is not None:
            val_loader = self._with_current_batch_size(val_loader)
        return self.train(self._with_current_batch_size(train_loader), val_loader, save_best=True)

    def test(self, test_loader):
        self.load_checkpoint()
        test_loss, test_acc, y_true, y_pred = self.validate(test_loader)
        self._compute_metrics("test", 0, test_loss, test_acc, y_true, y_pred, None)
        print(f"[TEST] Accuracy: {test_acc:.4f} | Loss: {test_loss:.4f}")
        return test_loss, test_acc, y_true, y_pred
