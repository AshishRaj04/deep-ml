import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    C = max(y) + 1

    X = np.c_[np.ones(X.shape[0]), X]
    N, M = X.shape
    coeff = np.zeros((M, C))
    y_onehot = np.eye(C)[y]
    losses = []

    for _ in range(iterations):
        z = X @ coeff

        z -= np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        pred = exp_z / np.sum(exp_z, axis=1, keepdims=True)

        loss = -np.sum(y_onehot * np.log(pred))
        losses.append(round(loss, 4))

        dw = X.T @ (pred - y_onehot)

        coeff -= learning_rate * dw

    return np.round(coeff.T, 4).tolist(), losses