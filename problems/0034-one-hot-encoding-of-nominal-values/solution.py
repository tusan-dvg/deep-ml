import numpy as np

def to_categorical(x, n_col=None):
    x = np.asarray(x, dtype=int)

    if n_col is None:
        n_col = np.max(x) + 1

    encode = np.eye(n_col)
    result = encode[x]

    return result