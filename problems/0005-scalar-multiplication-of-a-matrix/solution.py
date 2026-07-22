def scalar_multiply(matrix: list[list[int|float]], scalar: int|float) -> list[list[int|float]]:
    result = [ ]
    for row in matrix:
        new_row = []
        for char in row:
            new_row.append(char * scalar)
        result.append(new_row)
    return (result)