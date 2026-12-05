import numpy as np
def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    means = []
    matrix = np.array(matrix)
    n=len(matrix)
    # print(n)
    m=len(matrix[0])
    # print(m)
    if mode == "row":
        for i in range(n):
            mean = sum(matrix[i])/m
            means.append(float(mean))
        return means
    if mode == "column":
        for i in range(m):
            mean = sum(matrix[ : , i])/ n
            means.append(float(mean))
        return means