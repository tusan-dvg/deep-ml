import torch
from torch.utils.data import TensorDataset, DataLoader

def batch_stats(X, y):
    """Wrap X and y in TensorDataset + DataLoader(batch_size=4, shuffle=False).

    Return (num_batches, first_batch_X_shape_tuple).
    """
    num_batches = 0

    ds = TensorDataset(X,y)
    ds_loader = DataLoader(ds, batch_size = 4, shuffle =False)
    for batch_X, batch_Y in ds_loader:
        if num_batches == 0:
            shape = tuple(batch_X.shape)
        num_batches += 1
    return (num_batches, shape)