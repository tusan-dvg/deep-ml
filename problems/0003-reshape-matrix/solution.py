import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    razvertka = [ item for row in a for item in row]
    if len(razvertka) == new_shape[0] * new_shape[1]:
        result = []
        for i in range(0,len(razvertka),new_shape[1]):
            result.append(razvertka[i:i + new_shape[1]])
            
        return result
    else:
        return []