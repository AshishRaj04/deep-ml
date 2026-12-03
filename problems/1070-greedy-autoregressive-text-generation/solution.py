import numpy as np

def generate_greedy(model, idx: list, max_new_tokens: int, context_size: int) -> list:
    # Your code here
    idx = np.expand_dims(idx, axis=0)
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]  
        logits = model(idx_cond)
        logits = logits[:,-1,:]
        print(logits)
        e = np.exp(logits)
        print(e)
        probas = e / np.sum(e, axis=-1, keepdims=True)
        print(probas)
        next_id = np.argmax(probas, axis=-1, keepdims=True)
        print(next_id)
        idx = np.concatenate((idx, next_id), axis=-1)
        # break
    return idx