"""Pluggable core modules: MLP and Mamba blocks."""

import torch
import torch.nn as nn
from typing import Literal

from trm_grid.models.ternary import TernaryLinear


class MLPCore(nn.Module):
    """Simple MLP core for grid refinement."""
    
    def __init__(self, hidden_dim: int, expansion: int = 4, ternary: bool = False, dropout: float = 0.1):
        super().__init__()
        Linear = TernaryLinear if ternary else nn.Linear
        
        self.net = nn.Sequential(
            Linear(hidden_dim, hidden_dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            Linear(hidden_dim * expansion, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq, hidden_dim)"""
        return x + self.net(self.norm(x))


class MambaCore(nn.Module):
    """Mamba-style SSM core for grid refinement.
    
    Simplified implementation that doesn't require mamba-ssm package.
    Uses a selective scan approximation with gating.
    """
    
    def __init__(self, hidden_dim: int, state_dim: int = 16, ternary: bool = False, dropout: float = 0.1):
        super().__init__()
        Linear = TernaryLinear if ternary else nn.Linear
        
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        
        # Input projection
        self.in_proj = Linear(hidden_dim, hidden_dim * 2)
        
        # SSM parameters - project to state_dim for each hidden dimension
        self.A = nn.Parameter(torch.randn(state_dim) * 0.01)
        self.B_proj = Linear(hidden_dim, state_dim)
        self.C_proj = Linear(hidden_dim, state_dim)
        self.D = nn.Parameter(torch.ones(hidden_dim))
        
        # Delta (discretization) projection
        self.dt_proj = nn.Sequential(
            Linear(hidden_dim, state_dim),
            nn.Softplus(),
        )
        
        # Output projection
        self.out_proj = Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq, hidden_dim)"""
        residual = x
        x = self.norm(x)
        
        batch, seq_len, _ = x.shape
        
        # Project input
        xz = self.in_proj(x)
        x_in, z = xz.chunk(2, dim=-1)
        
        # Compute SSM parameters
        dt = self.dt_proj(x_in)  # (batch, seq, state_dim)
        B = self.B_proj(x_in)    # (batch, seq, state_dim)
        C = self.C_proj(x_in)    # (batch, seq, state_dim)
        
        # Discretize A: A is (state_dim,), dt is (batch, seq, state_dim)
        A = -torch.exp(self.A)  # (state_dim,)
        dA = torch.exp(dt * A)  # (batch, seq, state_dim)
        dB = dt * B  # (batch, seq, state_dim)
        
        # Selective scan (simplified) - process per hidden dim via projection
        # h: (batch, state_dim)
        h = torch.zeros(batch, self.state_dim, device=x.device, dtype=x.dtype)
        outputs = []
        
        # Project x_in to state_dim for the scan
        x_proj = self.B_proj(x_in)  # (batch, seq, state_dim)
        
        for t in range(seq_len):
            h = dA[:, t] * h + dB[:, t] * x_proj[:, t]  # (batch, state_dim)
            y_t = (h * C[:, t]).sum(-1, keepdim=True)  # (batch, 1)
            outputs.append(y_t)
        
        y_scan = torch.cat(outputs, dim=1)  # (batch, seq)
        
        # Expand back to hidden_dim and combine with input
        y = x_in + y_scan.unsqueeze(-1) * 0.1  # (batch, seq, hidden)
        
        # Add skip connection with D
        y = y + x_in * self.D
        
        # Gate and project
        y = y * torch.sigmoid(z)
        y = self.out_proj(y)
        y = self.dropout(y)
        
        return residual + y


def get_core(core_type: Literal['mlp', 'mamba'], hidden_dim: int, ternary: bool = False, **kwargs) -> nn.Module:
    """Factory function to get core module."""
    if core_type == 'mlp':
        return MLPCore(hidden_dim, ternary=ternary, **kwargs)
    elif core_type == 'mamba':
        return MambaCore(hidden_dim, ternary=ternary, **kwargs)
    else:
        raise ValueError(f"Unknown core type: {core_type}")
