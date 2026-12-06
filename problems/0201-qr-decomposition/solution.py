import numpy as np

def qr_decomposition(A: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
    """
    Perform QR decomposition using Gram-Schmidt process.
    
    Args:
        A: An m x n matrix represented as list of lists
    
    Returns:
        Tuple of (Q, R) where Q is orthogonal and R is upper triangular
    """
    # Your code here
    A = np.array(A)
    AT = A.T
    m = len(AT)
    Q = np.array([])

    v1 = AT[0]
    y1 = v1 

    v2 = AT[1]
    y2 = v2 - (np.dot(v2, v1) / np.dot(v1,v1)) * v1

    y1 = y1 / np.linalg.norm(y1)
    y2 = y2 / np.linalg.norm(y2)

    if m == 2: 
        Q = np.vstack((y1,y2)).T
        R = Q.T @ A
        return (Q,R)
    else:
        v3 = AT[2]
        y3 = v3 - np.dot(v3, y1) * y1 - np.dot(v3, y2) * y2
        y3 = y3/ np.linalg.norm(y3)
        Q = np.vstack((y1,y2,y3)).T
        R = Q.T @ A
        return (Q,R)