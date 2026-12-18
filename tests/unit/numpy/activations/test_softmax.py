"""Unit tests for the NumPy softmax activation function."""

import numpy as np
import pytest

from sequence_models.core.activations.softmax import softmax


class TestSoftmax:
    """Tests for softmax mathematical properties and behavior."""

    def test_known_values(self) -> None:
        """Verify softmax against a known probability distribution."""
        logits = np.array([2.5, 1.5, -0.5])

        actual = softmax(logits)
        expected = np.array([0.70538451, 0.25949646, 0.03511903])

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-6,
            atol=1e-8,
        )

    def test_probabilities_sum_to_one(self) -> None:
        """Verify that output probabilities sum to one."""
        logits = np.array([2.5, 1.5, -0.5])

        probabilities = softmax(logits)

        assert np.isclose(np.sum(probabilities), 1.0)

    def test_probabilities_are_non_negative(self) -> None:
        """Verify that all output probabilities are non-negative."""
        logits = np.array([2.5, 1.5, -0.5])

        probabilities = softmax(logits)

        assert np.all(probabilities >= 0.0)

    def test_probabilities_are_at_most_one(self) -> None:
        """Verify that no probability exceeds one."""
        logits = np.array([2.5, 1.5, -0.5])

        probabilities = softmax(logits)

        assert np.all(probabilities <= 1.0)

    def test_output_shape_matches_input(self) -> None:
        """Verify that softmax preserves the input shape."""
        logits = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        probabilities = softmax(logits)

        assert probabilities.shape == logits.shape

    def test_equal_logits_produce_uniform_distribution(self) -> None:
        """Verify uniform probabilities for identical logits."""
        logits = np.array([3.0, 3.0, 3.0, 3.0])

        probabilities = softmax(logits)

        expected = np.full(4, 0.25)

        np.testing.assert_allclose(probabilities, expected)

    def test_larger_logit_produces_larger_probability(self) -> None:
        """Verify that probability ordering follows logit ordering."""
        logits = np.array([1.0, 3.0, 2.0])

        probabilities = softmax(logits)

        assert probabilities[1] > probabilities[2] > probabilities[0]

    def test_numerical_stability_with_large_logits(self) -> None:
        """Verify stable output for very large positive logits."""
        logits = np.array([1000.0, 1001.0, 1002.0])

        probabilities = softmax(logits)

        assert np.all(np.isfinite(probabilities))
        assert np.isclose(np.sum(probabilities), 1.0)

    def test_numerical_stability_with_large_negative_logits(self) -> None:
        """Verify stable output for very large negative logits."""
        logits = np.array([-1000.0, -1001.0, -1002.0])

        probabilities = softmax(logits)

        assert np.all(np.isfinite(probabilities))
        assert np.isclose(np.sum(probabilities), 1.0)

    def test_shift_invariance(self) -> None:
        """Verify that adding a constant does not change probabilities."""
        logits = np.array([2.5, 1.5, -0.5])

        original = softmax(logits)
        shifted = softmax(logits + 100.0)

        np.testing.assert_allclose(original, shifted)

    def test_axis_wise_normalization(self) -> None:
        """Verify normalization along the specified axis."""
        logits = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        )

        probabilities = softmax(logits, axis=1)

        row_sums = np.sum(probabilities, axis=1)

        np.testing.assert_allclose(row_sums, np.ones(2))

    def test_column_wise_normalization(self) -> None:
        """Verify normalization along columns."""
        logits = np.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        )

        probabilities = softmax(logits, axis=0)

        column_sums = np.sum(probabilities, axis=0)

        np.testing.assert_allclose(column_sums, np.ones(3))


class TestSoftmaxValidation:
    """Tests for invalid inputs."""

    def test_rejects_non_numpy_input(self) -> None:
        """Verify that non-NumPy inputs raise TypeError."""
        with pytest.raises(TypeError, match="NumPy array"):
            softmax([1.0, 2.0, 3.0])  # type: ignore[arg-type]

    def test_rejects_empty_input(self) -> None:
        """Verify that empty arrays raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            softmax(np.array([]))

    @pytest.mark.parametrize(
        "logits",
        [
            np.array([1.0, np.nan, 3.0]),
            np.array([1.0, np.inf, 3.0]),
            np.array([1.0, -np.inf, 3.0]),
        ],
        ids=["nan", "positive-infinity", "negative-infinity"],
    )
    def test_rejects_non_finite_values(self, logits: np.ndarray) -> None:
        """Verify that non-finite logits raise ValueError."""
        with pytest.raises(ValueError, match="finite"):
            softmax(logits)
