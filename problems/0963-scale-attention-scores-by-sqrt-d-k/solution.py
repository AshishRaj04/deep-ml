import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    scores = Q @ K.T
    dk =K.shape[-1]
    scores = scores / np.sqrt(dk)
    scores = scores - np.max(scores)
    e = np.exp(scores)
    norm = np.sum(e, axis=-1, keepdims=True)
    return e/norm

