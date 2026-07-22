import numpy as np

def compressed_row_sparse_matrix(dense_matrix):
    matrix = np.array(dense_matrix)
    
    rows, cols = np.nonzero(matrix)
    values = matrix[rows, cols]
    
    counts_per_row = np.bincount(rows, minlength=matrix.shape[0])
    row_ptr = np.concatenate(([0], np.cumsum(counts_per_row)))
    
    return values.tolist(), cols.tolist(), row_ptr.tolist()