"""
Softmax converts raw logits into a normalized probability distribution,
commonly used for multi-class classification.

It transforms logits into values between 0 and 1 that sum to 1
along the selected axis.

Formula:
    sigma(z_i) = exp(z_i - m) / sum(exp(z_j - m))

    where m = max(z)

Steps:
1. Start with logits: [2.5, 1.5, -0.5].
2. Subtract max(logits) for numerical stability.
3. Apply exponential: [1.00, 0.37, 0.05].
4. Normalize by dividing each value by their sum.

Output:
    [0.705, 0.259, 0.035]

Result:
    [70.5%, 25.9%, 3.5%]

Properties:
- Every probability is between 0 and 1.
- Probabilities sum to 1 along the selected axis.
- Higher logits receive higher probabilities.
"""

import numpy as np
from numpy.typing import NDArray

def softmax(
    logits: NDArray[np.float64],
    axis: int = -1,
) -> NDArray[np.float64]:
    """
    Compute numerically stable softmax probabilities.

    Args:
        logits: Input array of raw, unnormalized scores.
        axis: Axis along which probabilities are normalized.
            Defaults to the last axis.

    Returns:
        Array of normalized probabilities with the same shape as logits.

    Raises:
        TypeError: If logits is not a NumPy array.
        ValueError: If logits is empty or contains non-finite values.
        np.exceptions.AxisError: If axis is invalid.
    """
    if not isinstance(logits, np.ndarray):
        raise TypeError("logits must be a NumPy array.")

    if logits.size == 0:
        raise ValueError("logits cannot be empty.")

    if not np.all(np.isfinite(logits)):
        raise ValueError("logits must contain only finite values.")

    # Step 1: Subtract the maximum for numerical stability.
    max_logits = np.max(logits, axis=axis, keepdims=True)
    stabilized_logits = logits - max_logits

    # Step 2: Apply the exponential function.
    exp_logits = np.exp(stabilized_logits)

    # Step 3: Normalize along the selected axis.
    sum_exp_logits = np.sum(exp_logits, axis=axis, keepdims=True)

    return exp_logits / sum_exp_logits
