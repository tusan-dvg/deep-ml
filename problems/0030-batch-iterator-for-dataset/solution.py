import numpy as np

def batch_iterator(X, y=None, batch_size=64):
    result = []

    for start in range(0, len(X), batch_size):
        end = start + batch_size

        X_batch = X[start:end]

        if y is not None:
            y_batch = y[start:end]
            result.append([X_batch, y_batch])
        else:
            result.append([X_batch])

    return result