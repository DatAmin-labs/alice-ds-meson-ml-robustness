"""Consistent binary-classification evaluation metrics."""

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def binary_classification_metrics(y_true, y_pred, y_probability) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }
