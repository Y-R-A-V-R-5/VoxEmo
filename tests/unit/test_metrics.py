import numpy as np

from src.evaluation.metrics import compute_metrics, expected_calibration_error

CL = ["a", "b", "c"]


def test_perfect_predictions():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.eye(3)[y] * 0.98 + 0.01
    m = compute_metrics(y, p, CL)
    assert m["accuracy"] == m["macro_f1"] == m["balanced_accuracy"] == 1.0
    assert m["mcc"] == 1.0 and m["roc_auc_ovr_macro"] == 1.0 and m["ece"] < 0.05


def test_macro_f1_differs_from_accuracy_when_imbalanced():
    y = np.array([0] * 90 + [1] * 10)
    p = np.tile([0.9, 0.05, 0.05], (100, 1))         # always predicts class 0
    m = compute_metrics(y, p, CL)
    assert m["accuracy"] == 0.9 and m["macro_f1"] < 0.5 and m["balanced_accuracy"] == 0.5


def test_subset_with_missing_classes_does_not_crash():
    y = np.array([0, 0, 1, 1])
    p = np.array([[.8, .1, .1], [.7, .2, .1], [.1, .8, .1], [.6, .3, .1]])
    m = compute_metrics(y, p, CL)
    assert 0 <= m["macro_f1"] <= 1 and m["per_class"]["c"]["support"] == 0


def test_overconfident_wrong_model_has_high_ece():
    y = np.zeros(50, int)
    p = np.tile([0.01, 0.99, 0.0], (50, 1))
    assert expected_calibration_error(y, p.argmax(1), p) > 0.9
