import torch
import torch.nn as nn


def two_layer_mlp_forward(x, w1, b1, w2, b2):
      
    first_layer = nn.Linear(2,2)
    with torch.no_grad():
        first_layer.weight.copy_(w1)
        first_layer.bias.copy_(b1)
    act = nn.ReLU()
    sec_layer = nn.Linear(2,1)
    with torch.no_grad():
        sec_layer.weight.copy_(w2)
        sec_layer.bias.copy_(b2)
    model = nn.Sequential(first_layer,
    act, 
    sec_layer)
    return model(x).item()
    