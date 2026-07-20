def matrix_dot_vector(a, b):
    rows_a = len(a)
    col_a = len(a[0])
    
    if col_a != len(b):
        return -1
    
    c = [0] * rows_a  # вектор, не матрица!
    
    for ind_row in range(rows_a):
        for k in range(col_a):
            c[ind_row] += a[ind_row][k] * b[k]
    
    return c


