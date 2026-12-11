import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    mean = np.mean(data, axis=0, keepdims=True)
    std = np.std(data, axis=0, keepdims=True)
    standardized_data = (data - mean) / std

    minimum = np.min(data, axis=0, keepdims=True)
    maximum = np.max(data, axis=0, keepdims=True)
    normalized_data = (data-minimum) / (maximum-minimum)
    return standardized_data, normalized_data