import torch

def softmax(t, dim):
    """Numerically stable softmax along dim.

    Args:
        t (torch.Tensor): input tensor
        dim (int): dimension along which to apply softmax

    Returns:
        torch.Tensor: tensor of same shape as t; slices along dim sum to 1
    """
    M = torch.amax(t, dim = dim, keepdim =True)
    t_new = t - M
    texp = torch.exp(t_new)
    tsum = torch.sum(texp, dim=dim, keepdim = True )
    return texp / tsum