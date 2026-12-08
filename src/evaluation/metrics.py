"""Classification metrics (numpy only, positive class = 1) + confusion-matrix plot."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """[[TN, FP], [FN, TP]]"""
    yt, yp = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tn = int(((yt == 0) & (yp == 0)).sum()); fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum()); tp = int(((yt == 1) & (yp == 1)).sum())
    return np.array([[tn, fp], [fn, tp]])


def classification_metrics(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    n = tn + fp + fn + tp
    div = lambda a, b: float(a / b) if b else 0.0
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"n": n, "accuracy": div(tp + tn, n), "precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def plot_confusion_matrix(cm, labels, title, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
