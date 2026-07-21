def transpose_matrix(a: list[list[int|float]]) -> list[list[int|float]]:   
    col_a = len(a[0])
    rows_a = len(a)
    result = []
    for i in range(col_a):
        new_row = []
        
        for char in a:
            new_row.append(char[i])

        result.append(new_row)
    return result