from typing import Any


def evaluate_predictions(
    y_true: Any,
    probabilities: Any,
    class_names: tuple[str, ...] = ("Normal", "Benign", "Malignant"),
) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 1:
        raise ValueError("y_true must be a one-dimensional array of class indices")
    if probabilities.ndim != 2 or probabilities.shape[1] != len(class_names):
        raise ValueError("probabilities must have one column per class")
    if len(y_true) != len(probabilities) or len(y_true) == 0:
        raise ValueError("y_true and probabilities must have the same nonzero length")
    if np.any(y_true < 0) or np.any(y_true >= len(class_names)):
        raise ValueError("y_true contains a class index outside class_names")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("probabilities must be in the range [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("each probability row must sum to 1")
    if set(y_true.tolist()) != set(range(len(class_names))):
        raise ValueError("y_true must contain at least one observation per class")

    y_pred = probabilities.argmax(axis=1)
    matrix = confusion_matrix(
        y_true, y_pred, labels=np.arange(len(class_names))
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )
    specificity = []
    for index in range(len(class_names)):
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = matrix.sum() - (
            true_positive + false_negative + false_positive
        )
        denominator = true_negative + false_positive
        specificity.append(true_negative / denominator if denominator else 0.0)

    auc = roc_auc_score(
        y_true,
        probabilities,
        labels=np.arange(len(class_names)),
        multi_class="ovr",
        average=None,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": matrix,
        "per_class": {
            name: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "specificity": float(specificity[index]),
                "roc_auc_ovr": float(auc[index]),
                "support": int(support[index]),
            }
            for index, name in enumerate(class_names)
        },
        "macro": {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "f1": float(f1.mean()),
            "specificity": float(np.mean(specificity)),
            "roc_auc_ovr": float(np.mean(auc)),
        },
        "weighted": {
            "precision": float(np.average(precision, weights=support)),
            "recall": float(np.average(recall, weights=support)),
            "f1": float(np.average(f1, weights=support)),
            "specificity": float(np.average(specificity, weights=support)),
            "roc_auc_ovr": float(np.average(auc, weights=support)),
        },
    }


def bootstrap_recall_intervals(
    y_true: Any,
    probabilities: Any,
    *,
    class_index: int = 2,
    resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    import numpy as np
    from sklearn.metrics import recall_score

    y_true = np.asarray(y_true, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_true.ndim != 1 or probabilities.ndim != 2 or len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have matching rows")
    if class_index < 0 or class_index >= probabilities.shape[1]:
        raise ValueError("class_index is outside the probability columns")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    if np.any(y_true < 0) or np.any(y_true >= probabilities.shape[1]):
        raise ValueError("y_true contains a class index outside the probability columns")
    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain non-finite values")
    if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
        raise ValueError("probabilities must be in the range [0, 1]")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("each probability row must sum to 1")
    predicted = probabilities.argmax(axis=1)
    class_rows = np.flatnonzero(y_true == class_index)
    if len(class_rows) == 0:
        raise ValueError("Cannot bootstrap recall: class has no test observations")

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(resamples):
        sample = rng.choice(class_rows, size=len(class_rows), replace=True)
        scores.append(
            recall_score(
                y_true[sample],
                predicted[sample],
                labels=[class_index],
                average="macro",
                zero_division=0,
            )
        )
    lower, upper = np.percentile(scores, [2.5, 97.5])
    return float(lower), float(upper)
