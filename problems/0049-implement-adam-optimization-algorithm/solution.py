import numpy as np

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10):
    # Note: `f` is accepted only for interface parity with the PyTorch/Tinygrad
    # variants, which derive gradients from it via autograd. This version uses
    # `grad` only — the objective value `f` is never evaluated.
    # Your code here
    mt = 0 
    vt = 0
    theta = np.array(x0, dtype=float)
    for t in range(1,num_iterations + 1):
        gt = grad(theta)
        mt = beta1 * mt + (1 - beta1) * gt
        vt = beta2 * vt + (1 - beta2) * gt**2
        mt_ = mt/(1 - beta1 ** t)
        vt_ = vt/(1 - beta2 ** t)
        theta -= learning_rate * mt_ / (np.sqrt(vt_) + epsilon)
    return theta