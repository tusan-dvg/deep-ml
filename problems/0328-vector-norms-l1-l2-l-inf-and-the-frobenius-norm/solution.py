import numpy as np

def compute_norm(arr: np.ndarray, norm_type: str) -> float:
    arr = np.array(arr)
    if norm_type == 'l1':
        result =  np.linalg.norm(arr, ord = 1)
    elif norm_type == 'l2':
        result = np.linalg.norm(arr)
    else:
        result = np.linalg.norm(arr, ord = "fro")
    return result 