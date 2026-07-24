def matrix_determinant_and_trace(matrix: list[list[float]]) -> tuple[float, float]:
    trace = sum(matrix[i][i] for i in range(len(matrix)))
    
    def det(matrix):
        cols = len(matrix[0])
        local_det = 0 
        if cols == 1:
            return matrix
        if cols == 2:
            return matrix[0][0] * matrix[1][1] - matrix[1][0] * matrix[0][1]
        for j in range(cols):
            zagotovka = matrix[1:]
            new_matrix =  [row[:j] + row[j+1:] for row in zagotovka]
            local_det += (-1)**j * matrix[0][j] * det(new_matrix)
        return local_det
    return  float(det(matrix)), float(trace)