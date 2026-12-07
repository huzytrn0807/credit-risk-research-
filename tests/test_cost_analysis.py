import pytest

from src.cost_analysis import calculate_cost, optimal_cost_threshold


def test_calculate_cost_known_values():
    y_true = [0, 0, 1, 1]
    y_proba = [0.2, 0.8, 0.3, 0.9]

    result = calculate_cost(y_true, y_proba, c_fp=1, c_fn=5, threshold=0.5)

    assert set(result.keys()) == {"fp", "fn", "total_cost", "average_cost"}
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["total_cost"] == pytest.approx(6.0)
    assert result["average_cost"] == pytest.approx(1.5)


def test_calculate_cost_zero_error():
    y_true = [0, 0, 1, 1]
    y_proba = [0.1, 0.2, 0.8, 0.9]

    result = calculate_cost(y_true, y_proba, c_fp=1, c_fn=10, threshold=0.5)

    assert result["fp"] == 0
    assert result["fn"] == 0
    assert result["total_cost"] == pytest.approx(0.0)
    assert result["average_cost"] == pytest.approx(0.0)


def test_optimal_cost_threshold():
    assert optimal_cost_threshold(1, 1) == pytest.approx(0.5)
    assert optimal_cost_threshold(1, 5) == pytest.approx(1 / 6)
    assert optimal_cost_threshold(1, 10) == pytest.approx(1 / 11)


def test_calculate_cost_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_cost([0, 1], [0.2, 0.8], c_fp=-1, c_fn=5, threshold=0.5)

    with pytest.raises(ValueError):
        calculate_cost([0, 1], [0.2, 1.2], c_fp=1, c_fn=5, threshold=0.5)

    with pytest.raises(ValueError):
        calculate_cost([0, 1], [0.2, 0.8], c_fp=1, c_fn=5, threshold=1.5)