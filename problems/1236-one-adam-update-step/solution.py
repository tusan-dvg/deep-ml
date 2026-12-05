import torch

def adam_step(w, grad, m, v, t, lr, beta1, beta2, eps):
    """One Adam update with bias-corrected moments.

    Args:
        w: current parameters (torch.Tensor)
        grad: gradient of the loss w.r.t. w (torch.Tensor)
        m: first moment estimate (torch.Tensor)
        v: second moment estimate (torch.Tensor)
        t: timestep, 1-indexed (int)
        lr: learning rate (float)
        beta1: exp. decay for first moment (float)
        beta2: exp. decay for second moment (float)
        eps: numerical stability constant (float)

    Returns:
        Tuple (w_new, m_new, v_new) as torch.Tensor values.
    """
    m1 = beta1 * m +(1-beta1)*grad
    v1 = beta2 * v + (1 - beta2)*grad**2
    m_ = m1/(1 - beta1**t)
    v_ = v1/(1 - beta2**t)
    w1 = w - lr * m_ / (v_**(1/2) + eps)
    return (w1, m1, v1)