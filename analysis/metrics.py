import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


def rates_from_counts(tp, tn, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    total = tp + tn + fp + fn
    return {
        'accuracy': (tp + tn) / total if total else 0,
        'specificity': tn / (tn + fp) if tn + fp else 0,
        'precision': precision,
        'recall': recall,
        'f1_score': 2 * precision * recall / (precision + recall) if precision + recall else 0,
    }


def binary_metrics(y_true, y_pred):
    """Metrics with class 1 (PUV) as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return rates_from_counts(tp, tn, fp, fn)


def metrics_ci95(y_true, y_pred, output_path, n_bootstrap=2000, seed=1):
    """95% percentile bootstrap confidence intervals of the metrics, resampling the test cases with replacement."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    point_estimates = binary_metrics(y_true, y_pred)
    bootstrap = {metric: [] for metric in point_estimates}
    for _ in range(n_bootstrap):
        indices = rng.integers(0, len(y_true), len(y_true))
        for metric, value in binary_metrics(y_true[indices], y_pred[indices]).items():
            bootstrap[metric].append(value)
    rows = [{'metric': metric, 'value': value,
             'ci95_low': np.percentile(bootstrap[metric], 2.5), 'ci95_high': np.percentile(bootstrap[metric], 97.5)}
            for metric, value in point_estimates.items()]
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False, sep=';')
    print(f"Metrics with 95% CI (bootstrap, {n_bootstrap} samples, n={len(y_true)}):")
    for row in rows:
        print(f"  {row['metric']:<12} {row['value']:.3f}  [{row['ci95_low']:.3f}, {row['ci95_high']:.3f}]")
    print(f"95% CI saved to {output_path}")
    return result


def plot_confusion_matrix(y_true, y_pred, label_dict, output_path):
    labels = sorted(label_dict)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    display_labels = [label_dict[label] for label in labels]
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(matrix, index=display_labels, columns=display_labels))
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(matrix, display_labels=display_labels).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Confusion matrix saved to: {output_path}")
