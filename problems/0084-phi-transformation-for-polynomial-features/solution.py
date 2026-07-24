
import numpy as np

def phi_transform(data: list[float], degree: int) -> list[list[float]]:   
    if degree < 0:
        return []
    else:
        data = np.array(data)
        ldegree = np.arange(degree + 1)
        result = np.array([ data[i]**ldegree for i in range(len(data))])
        return result