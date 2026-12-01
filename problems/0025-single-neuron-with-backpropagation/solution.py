import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    
    weights = initial_weights.copy()
    bias = initial_bias
    mse_values = []
    for i in range(epochs):
        
        z = features @ weights + bias 
        sigma = 1 / (1 + np.exp(-z))
        L = np.mean((labels - sigma)**2)
        dL_dsigma = 2 / len(labels) * (sigma - labels)
        dsigma_dz = sigma * (1 - sigma)
        dL_dz = dL_dsigma * dsigma_dz
        dz_dw = features
        dL_dw = dL_dz @ dz_dw
        dL_db = np.sum(dL_dz)
        weights -= learning_rate * dL_dw
        bias -= learning_rate * dL_db
        mse_values.append(L)
    return np.round(weights, 4), float(np.round(bias, 4)), np.round(mse_values, 4).tolist()