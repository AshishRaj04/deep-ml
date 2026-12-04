import numpy as np

def kv_cache_attention_step(x_new: np.ndarray, W_Q: np.ndarray, W_K: np.ndarray, W_V: np.ndarray, cache: tuple) -> tuple:
    """
    Perform a single attention step with KV caching.
    
    Args:
        x_new: New token embedding, shape (d_model,)
        W_Q: Query projection matrix, shape (d_model, d_k)
        W_K: Key projection matrix, shape (d_model, d_k)
        W_V: Value projection matrix, shape (d_model, d_v)
        cache: Tuple (K_cache, V_cache) or None if first step
    
    Returns:
        Tuple (output, updated_cache)
    """
    query = x_new @ W_Q
    key = x_new @ W_K
    key = key[None, :]
    value = x_new @ W_V
    value = value[None, : ]

    dk = W_K.shape[-1]

    if cache is None:
        # store K and V 
        # cache += (key, value)
        K_new = key
        V_new = value
    else:
        K_cache, V_cache = cache
        K_new = np.vstack([K_cache, key])
        V_new = np.vstack([V_cache, value])
        
    
    score = (query @ K_new.T) / np.sqrt(dk)
    score = score - score.max()
    e = np.exp(score)
    proab = e / np.sum(e, axis=-1, keepdims=True)
    wei = proab @ V_new

    return wei, (K_new, V_new)