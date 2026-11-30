import numpy as np

def layer_normalization(X: np.ndarray, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-5) -> np.ndarray:
    """
    Perform Layer Normalization.
    """
    
    mean = np.mean(X, axis=-1,keepdims=True)
    var = np.var(X, axis=-1,keepdims=True)
    z = gamma * ((X - mean) / np.sqrt(var + epsilon)) + beta
    return z
    