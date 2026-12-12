import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here
    X = np.c_[np.ones(X.shape[0]), X]
    theta = np.zeros(X.shape[1])
    losses = []

    
    for iter in range(iterations):
        z = X @ theta
        pred = 1 / (1 + np.exp(-z))
        
        loss = -np.sum(
            y * np.log(pred) +
            (1-y) * np.log(1-pred))
        
        losses.append(round(loss, 4))
        
        dw = X.T @ (pred - y)

        theta -= learning_rate * dw

    return np.round(theta, 4).tolist(), losses