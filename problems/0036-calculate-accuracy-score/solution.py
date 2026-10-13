import numpy as np

def accuracy_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    correct = y_true == y_pred
    return np.mean(correct)