import numpy as np


def ridge_scores(matrix, targets, support, *, weights=None, penalty=0.1):
    """Standardize on support, then fit a regularized linear model with an intercept."""
    examples = matrix[support]
    center = examples.mean(axis=0)
    scale = examples.std(axis=0)
    scale[scale == 0] = 1
    inputs = (matrix - center) / scale
    design = np.column_stack((np.ones(len(inputs)), inputs))
    train = design[support]
    weighted = train.T / len(train) if weights is None else train.T * weights / len(train)
    regularizer = np.diag([0.0] + [penalty] * matrix.shape[1])
    model = np.linalg.solve(weighted @ train + regularizer, weighted @ targets[support])
    return design @ model, {"center": center.tolist(), "scale": scale.tolist(), "weights": model.tolist()}
