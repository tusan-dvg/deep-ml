import numpy as np
def feature_scaling(data: np.ndarray):
    mu = np.mean(data, axis=0)
    sigma = np.std(data, axis=0)
    standardized_data = (data - mu) / sigma

    minimum = np.min(data, axis=0)
    maximum = np.max(data, axis=0)
    normalized_data = (data - minimum) / (maximum - minimum)

    return standardized_data, normalized_data