import numpy as np

def linear_regression_normal_equation(X: list[list[float]], y: list[float]) -> list[float]:
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)

    crotch = X.T @ y
    theta = np.linalg.inv(X.T @ X) @ crotch

    return theta.tolist()