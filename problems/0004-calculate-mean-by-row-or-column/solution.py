def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    rows = len(matrix)
    col = len(matrix[0])
    if mode == 'column':
        result = [ ]
        for i in range(col):
            s = 0 
            for char in matrix:
                s += char[i]
                
            result.append(s/rows)
        return result
    else:
        result = [ ]
        for item in matrix:
            result.append(sum(item) / col)
        return result