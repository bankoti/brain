"""TRM-like recursive refinement model for grid states."""

import torch
import torch.nn as nn
from typing import Literal, Optional, List

from trm_grid.models.core import get_core
from trm_grid.models.ternary import TernaryLinear


class TRMModel(nn.Module):
    """Think-Refine-Memory style recursive refinement over grid states.
    
    The model iteratively refines a grid state through multiple passes,
    using a pluggable core module (MLP or Mamba).
    """
    
    def __init__(
        self,
        grid_size: int = 9,
        num_classes: int = 10,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_steps: int = 5,
        core_type: Literal['mlp', 'mamba'] = 'mlp',
        ternary: bool = False,
        share_weights: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.grid_size = grid_size
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_steps = num_steps
        self.share_weights = share_weights
        
        Linear = TernaryLinear if ternary else nn.Linear
        
        # Input embedding: grid cell values to hidden dim
        self.embed = nn.Embedding(num_classes, hidden_dim)
        
        # Positional encoding for grid positions
        self.pos_embed = nn.Parameter(torch.randn(1, grid_size * grid_size, hidden_dim) * 0.02)
        
        # Core refinement layers
        if share_weights:
            self.layers = nn.ModuleList([
                get_core(core_type, hidden_dim, ternary=ternary, dropout=dropout)
                for _ in range(num_layers)
            ])
        else:
            # Separate weights for each refinement step
            self.layers = nn.ModuleList([
                nn.ModuleList([
                    get_core(core_type, hidden_dim, ternary=ternary, dropout=dropout)
                    for _ in range(num_layers)
                ])
                for _ in range(num_steps)
            ])
        
        # Step embedding for refinement iteration
        self.step_embed = nn.Embedding(num_steps, hidden_dim)
        
        # Output projection
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = Linear(hidden_dim, num_classes)
        
        # Memory state for refinement
        self.memory_proj = Linear(hidden_dim, hidden_dim)
    
    def forward(
        self, 
        x: torch.Tensor, 
        num_steps: Optional[int] = None,
        return_intermediates: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: Input grid (batch, grid_size, grid_size) with integer values
            num_steps: Override number of refinement steps
            return_intermediates: Return predictions at each step
            
        Returns:
            Output logits (batch, grid_size, grid_size, num_classes)
            Optionally: list of intermediate predictions
        """
        batch_size = x.shape[0]
        steps = num_steps or self.num_steps
        
        # Flatten grid and embed
        x_flat = x.view(batch_size, -1)  # (batch, grid_size^2)
        h = self.embed(x_flat)  # (batch, grid_size^2, hidden_dim)
        h = h + self.pos_embed
        
        # Initialize memory
        memory = torch.zeros_like(h)
        
        intermediates = []
        
        # Recursive refinement loop
        for step in range(steps):
            # Add step embedding
            step_emb = self.step_embed(torch.tensor(step, device=x.device))
            h_step = h + step_emb.unsqueeze(0).unsqueeze(0)
            
            # Incorporate memory
            h_step = h_step + self.memory_proj(memory)
            
            # Apply core layers
            if self.share_weights:
                for layer in self.layers:
                    h_step = layer(h_step)
            else:
                for layer in self.layers[step]:
                    h_step = layer(h_step)
            
            # Update memory with residual
            memory = memory + h_step * 0.1
            
            # Update hidden state
            h = h + h_step
            
            if return_intermediates:
                out = self.output_proj(self.output_norm(h))
                out = out.view(batch_size, self.grid_size, self.grid_size, -1)
                intermediates.append(out)
        
        # Final output
        out = self.output_proj(self.output_norm(h))
        out = out.view(batch_size, self.grid_size, self.grid_size, -1)
        
        if return_intermediates:
            return out, intermediates
        return out
    
    def predict(self, x: torch.Tensor, num_steps: Optional[int] = None) -> torch.Tensor:
        """Get predicted grid values."""
        logits = self.forward(x, num_steps=num_steps)
        return logits.argmax(dim=-1)
