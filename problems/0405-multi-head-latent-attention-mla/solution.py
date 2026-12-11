import numpy as np

def multi_head_latent_attention(
    X: np.ndarray,
    W_dkv: np.ndarray,
    W_uk: np.ndarray,
    W_uv: np.ndarray,
    W_dq: np.ndarray,
    W_uq: np.ndarray,
    W_o: np.ndarray,
    n_heads: int
) -> tuple:
    """
    Perform Multi-Head Latent Attention (MLA).
    
    Args:
        X: Input tensor of shape (seq_len, d_model)
        W_dkv: Down-projection for KV compression (d_model, d_c_kv)
        W_uk: Up-projection for keys (d_c_kv, d_model)
        W_uv: Up-projection for values (d_c_kv, d_model)
        W_dq: Down-projection for query compression (d_model, d_c_q)
        W_uq: Up-projection for queries (d_c_q, d_model)
        W_o: Output projection (d_model, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Tuple of (output, c_kv) where:
        - output: shape (seq_len, d_model)
        - c_kv: compressed KV latent of shape (seq_len, d_c_kv)
    """
    comp_kv = X @ W_dkv 
    comp_q = X @ W_dq 

    query = comp_q @ W_uq 
    key = comp_kv @ W_uk  
    value = comp_kv @ W_uv 

    dk = key.shape[-1]
    head_d = dk // n_heads

    head_attentions = []

    for i in range(n_heads):

        start = i * head_d
        end = start + head_d

        q = query[:, start:end]
        k = key[:, start:end]
        v = value[:, start:end]
        
        score = q @ k.T 
        score = score / np.sqrt(head_d) 
        score = score - np.max(score, axis=-1, keepdims=True) 
        
        e = np.exp(score) 
        norm = np.sum(e, axis=-1, keepdims=True) 
    
        softmax = e/norm 
        out = softmax @ v
        head_attentions.append(out)
    output = np.concatenate(head_attentions, axis=-1)
    output = output @ W_o
    return  output , comp_kv