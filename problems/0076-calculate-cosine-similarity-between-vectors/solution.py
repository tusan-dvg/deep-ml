import numpy as np

def cosine_similarity(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)
    result = v1.dot(v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return result 