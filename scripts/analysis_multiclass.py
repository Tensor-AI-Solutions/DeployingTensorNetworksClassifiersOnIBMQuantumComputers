from pathlib import Path
import numpy as np
import pandas as pd


# Loading
def load_test_indices(filename: Path) -> np.ndarray:
    """Load the indices of the samples used in every circuit."""

    if filename.suffix == ".npy":
        return np.asarray(np.load(filename), dtype=int).ravel()

    return np.loadtxt(filename, dtype=int).ravel()


def load_dataset_labels(filename: Path) -> np.ndarray:
    """Load the original MNIST/FASHION-MNIST labels: 0, 1, ..., 9."""

    return np.asarray(np.load(filename), dtype=int).ravel()


def load_circuit_results(filename: Path) -> pd.DataFrame:
    """
    Load one circuit result file.

    Expected format per row:

        sample_index   p_correct   p_correct_std   qpu_time

    Example:
        1234  0.603820  0.012300  25
    """

    df = pd.read_csv(
        filename,
        sep=r"\s+",
        header=None,
        names=[
            "sample_index",
            "p_correct",
            "p_correct_std",
            "qpu_time",
        ],
    )

    df["sample_index"] = df["sample_index"].astype(int)

    return df



def binary_predictions(
    p1: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Convert probabilities to binary predictions."""

    return (
        p1 >= threshold
    ).astype(int)


def binary_confusion_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
):
    """Return TP, TN, FP and FN."""

    tp = np.sum(
        (y_true == 1)
        & (y_pred == 1)
    )

    tn = np.sum(
        (y_true == 0)
        & (y_pred == 0)
    )

    fp = np.sum(
        (y_true == 0)
        & (y_pred == 1)
    )

    fn = np.sum(
        (y_true == 1)
        & (y_pred == 0)
    )

    return tp, tn, fp, fn


# Requested binary statistics
def true_positive_rate(
    tp: int,
    fn: int,
) -> float:
    """
    TPR = sensitivity = recall.

        TP
    -----------
     TP + FN
    """

    denominator = tp + fn

    return (
        tp / denominator
        if denominator > 0
        else np.nan
    )


def true_negative_rate(
    tn: int,
    fp: int,
) -> float:
    """
    TNR = specificity.

        TN
    -----------
     TN + FP
    """

    denominator = tn + fp

    return (
        tn / denominator
        if denominator > 0
        else np.nan
    )


def false_positive_rate(
    fp: int,
    tn: int,
) -> float:
    """
    FPR = 1 - specificity.

        FP
    -----------
     FP + TN
    """

    denominator = fp + tn

    return (
        fp / denominator
        if denominator > 0
        else np.nan
    )


def balanced_accuracy(
    tpr: float,
    tnr: float,
) -> float:
    """
    Balanced accuracy gives equal importance to
    positive and negative samples.

        TPR + TNR
    ----------------
            2
    """

    return 0.5 * (
        tpr + tnr
    )


def average_confidence(
    p1: np.ndarray,
    binary_true: np.ndarray,
):
    """
    Compute average confidence assigned to the correct class.

    Returns:

    mean_positive_confidence = mean P1 over actual positive samples
    mean_negative_confidence = mean P0 over actual negative samples

        balanced_confidence =
            (mean_positive_confidence
             + mean_negative_confidence) / 2

        overall_correct_confidence =
            mean probability assigned to true binary class
    """

    positive_mask = (
        binary_true == 1
    )

    negative_mask = (
        binary_true == 0
    )

    p0 = 1.0 - p1

    mean_positive_confidence = (
        np.mean(p1[positive_mask])
        if np.any(positive_mask)
        else np.nan
    )

    mean_negative_confidence = (
        np.mean(p0[negative_mask])
        if np.any(negative_mask)
        else np.nan
    )

    balanced_confidence = (
        0.5
        * (
            mean_positive_confidence
            + mean_negative_confidence
        )
    )

    correct_probability = np.where(
        binary_true == 1,
        p1,
        p0,
    )

    overall_correct_confidence = (
        np.mean(correct_probability)
    )

    return (
        mean_positive_confidence,
        mean_negative_confidence,
        balanced_confidence,
        overall_correct_confidence,
    )


# Multiclass reconstruction
def reconstruct_multiclass_prediction(probability_matrix: np.ndarray) -> np.ndarray:
    """
    Reconstruct MNIST/FASHION-MNIST prediction.

    probability_matrix[i, k]
        = P1 from circuit k for sample i.

    Prediction:

        y_hat_i = argmax_k P1(k | x_i)
    """

    return np.argmax(
        probability_matrix,
        axis=1,
    )


def confusion_matrix_multiclass(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> np.ndarray:
    """
    Construct the multiclass confusion matrix.

    rows    = true class
    columns = predicted class
    """

    matrix = np.zeros(
        (
            num_classes,
            num_classes,
        ),
        dtype=int,
    )

    for true_label, predicted_label in zip(
        y_true,
        y_pred,
    ):
        matrix[
            true_label,
            predicted_label,
        ] += 1

    return matrix


# Multiclass per-class statistics
def precision_per_class(
    confusion_matrix: np.ndarray,
) -> np.ndarray:
    """
    Precision_k = TP_k / (TP_k + FP_k)

    Of everything predicted as class k
    """

    num_classes = (
        confusion_matrix.shape[0]
    )

    precision = np.zeros(
        num_classes,
        dtype=float,
    )

    for k in range(num_classes):

        tp = confusion_matrix[k, k]

        fp = (
            confusion_matrix[:, k].sum()
            - tp
        )

        denominator = tp + fp

        precision[k] = (
            tp / denominator
            if denominator > 0
            else np.nan
        )

    return precision


def recall_per_class(
    confusion_matrix: np.ndarray,
) -> np.ndarray:
    """
    Recall_k = TP_k / (TP_k + FN_k)

    Of all actual examples belonging to class k,
    how many were correctly found?
    """

    num_classes = (
        confusion_matrix.shape[0]
    )

    recall = np.zeros(
        num_classes,
        dtype=float,
    )

    for k in range(num_classes):

        tp = confusion_matrix[k, k]

        fn = (
            confusion_matrix[k, :].sum()
            - tp
        )

        denominator = tp + fn

        recall[k] = (
            tp / denominator
            if denominator > 0
            else np.nan
        )

    return recall


def f1_per_class(
    precision: np.ndarray,
    recall: np.ndarray,
) -> np.ndarray:
    """
    F1_k = harmonic mean of precision and recall.
    """

    f1 = np.zeros_like(
        precision,
        dtype=float,
    )

    for k in range(
        len(precision)
    ):

        denominator = (
            precision[k]
            + recall[k]
        )

        f1[k] = (2.0* precision[k]* recall[k]/ denominator if denominator > 0 else np.nan)

    return f1


def multiclass_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """Overall multiclass classification accuracy."""

    return float(np.mean(y_true == y_pred))



# Analysis of one binary circuit
def analyze_binary_circuit(
    circuit_class: int,
    true_digits: np.ndarray,
    p1: np.ndarray,
):
    """Calculate all binary statistics for circuit k."""

    binary_true = (
        true_digits
        == circuit_class
    ).astype(int)

    binary_pred = (
        binary_predictions(p1)
    )

    tp, tn, fp, fn = (
        binary_confusion_counts(
            binary_true,
            binary_pred,
        )
    )

    tpr = true_positive_rate(
        tp,
        fn,
    )

    tnr = true_negative_rate(
        tn,
        fp,
    )

    fpr = false_positive_rate(
        fp,
        tn,
    )

    bal_acc = balanced_accuracy(
        tpr,
        tnr,
    )

    (
        positive_confidence,
        negative_confidence,
        balanced_confidence,
        overall_confidence,
    ) = average_confidence(
        p1,
        binary_true,
    )

    return {
        "class": circuit_class,

        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,

        "TPR": tpr,
        "TNR": tnr,
        "FPR": fpr,

        "balanced_accuracy": (
            bal_acc
        ),

        "mean_P1_given_positive": (
            positive_confidence
        ),

        "mean_P0_given_negative": (
            negative_confidence
        ),

        "balanced_confidence": (
            balanced_confidence
        ),

        "overall_correct_confidence": (
            overall_confidence
        ),
    }
