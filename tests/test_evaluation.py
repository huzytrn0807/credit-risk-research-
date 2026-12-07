import pytest

from src.evaluation import evaluate_model


def test_evaluate_model_perfect_predictions():
    y_true = [0, 0, 1, 1]
    y_proba = [0.0, 0.0, 1.0, 1.0]

    result = evaluate_model(y_true, y_proba, threshold=0.5)

    assert set(result.keys()) == {"auc", "f1", "brier_score"}
    assert result["auc"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(1.0)
    assert result["brier_score"] == pytest.approx(0.0)


def test_threshold_affects_f1_only():
    y_true = [0, 0, 1, 1]
    y_proba = [0.2, 0.4, 0.6, 0.8]

    res_default = evaluate_model(y_true, y_proba, threshold=0.5)
    res_strict = evaluate_model(y_true, y_proba, threshold=0.7)

    assert res_default["auc"] == pytest.approx(res_strict["auc"])
    assert res_default["brier_score"] == pytest.approx(res_strict["brier_score"])
    assert res_default["f1"] != res_strict["f1"]


def test_evaluate_model_invalid_probabilities():
    with pytest.raises(ValueError):
        evaluate_model([0, 1], [-0.1, 0.8])

    with pytest.raises(ValueError):
        evaluate_model([0, 1], [0.2, 1.5])


def test_evaluate_model_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_model([0, 1, 0], [0.2, 0.8])