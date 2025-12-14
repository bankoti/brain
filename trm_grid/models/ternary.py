"""Ternary weight quantization for Linear layers."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def ternary_quantize(weights: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Quantize weights to -1, 0, +1 based on threshold."""
    scale = weights.abs().mean()
    thresh = threshold * scale
    quantized = torch.zeros_like(weights)
    quantized[weights > thresh] = 1.0
    quantized[weights < -thresh] = -1.0
    return quantized


class TernaryLinear(nn.Module):
    """Linear layer with ternary (-1/0/+1) weights during forward pass.
    
    Uses straight-through estimator for gradients during training.
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True, threshold: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.threshold = threshold
        
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / (fan_in ** 0.5)
            nn.init.uniform_(self.bias, -bound, bound)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            # Straight-through estimator: quantize forward, full precision backward
            quantized = ternary_quantize(self.weight, self.threshold)
            weight = self.weight + (quantized - self.weight).detach()
        else:
            weight = ternary_quantize(self.weight, self.threshold)
        
        return F.linear(x, weight, self.bias)
    
    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'
