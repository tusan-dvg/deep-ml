
import numpy as np

def pegasos_kernel_svm(
    data: np.ndarray,
    labels: np.ndarray,
    kernel='linear',
    lambda_val=0.01,
    iterations=100,
    sigma=1.0
) -> tuple:

    n = len(data)
    b = 0.0
    alpha = np.zeros(n)

    for t in range(1, iterations + 1):
        nt = 1 / (lambda_val * t)

        for i in range(n):
            g_i = b

            for j in range(n):

                if kernel == 'linear':
                    K = np.dot(data[j], data[i])

                elif kernel == 'rbf':
                    dist_sq = np.sum((data[j] - data[i]) ** 2)
                    K = np.exp(-dist_sq / (2 * sigma ** 2))

                else:
                    raise ValueError("Unknown kernel")

                g_i += alpha[j] * labels[j] * K

            if labels[i] * g_i < 1:
                alpha[i] += nt * (1 - lambda_val * alpha[i])
                b += nt * labels[i]

            else:
                alpha[i] -= nt * lambda_val * alpha[i]

    return alpha.tolist(), float(b)
