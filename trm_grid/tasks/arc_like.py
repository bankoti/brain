"""ARC-like grid transformation dataset generator."""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, Callable, List


class ARCLikeDataset(Dataset):
    """Generate ARC-like grid transformation tasks.
    
    Includes various transformation types:
    - Color mapping
    - Rotation/reflection
    - Pattern completion
    - Object counting/marking
    - Flood fill
    """
    
    TRANSFORMS = [
        'color_swap',
        'rotate_90',
        'flip_horizontal',
        'flip_vertical',
        'fill_enclosed',
        'mark_corners',
        'expand_pattern',
        'count_mark',
    ]
    
    def __init__(
        self,
        num_samples: int = 1000,
        grid_size: int = 9,
        num_colors: int = 10,
        transforms: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ):
        """
        Args:
            num_samples: Number of samples to generate
            grid_size: Size of the grid
            num_colors: Number of distinct colors (0-9)
            transforms: List of transform types to use (None = all)
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.num_colors = num_colors
        self.transforms = transforms or self.TRANSFORMS
        
        self.rng = np.random.RandomState(seed)
        self.inputs, self.outputs = self._generate_all()
    
    def _random_grid(self, sparsity: float = 0.7) -> np.ndarray:
        """Generate a random sparse grid."""
        grid = np.zeros((self.grid_size, self.grid_size), dtype=np.int64)
        num_filled = int(self.grid_size * self.grid_size * (1 - sparsity))
        positions = self.rng.choice(
            self.grid_size * self.grid_size,
            size=num_filled,
            replace=False
        )
        colors = self.rng.randint(1, self.num_colors, size=num_filled)
        for pos, color in zip(positions, colors):
            grid[pos // self.grid_size, pos % self.grid_size] = color
        return grid
    
    def _color_swap(self, grid: np.ndarray) -> np.ndarray:
        """Swap two colors."""
        result = grid.copy()
        colors = np.unique(grid[grid > 0])
        if len(colors) >= 2:
            c1, c2 = self.rng.choice(colors, size=2, replace=False)
            result[grid == c1] = c2
            result[grid == c2] = c1
        return result
    
    def _rotate_90(self, grid: np.ndarray) -> np.ndarray:
        """Rotate grid 90 degrees clockwise."""
        return np.rot90(grid, k=-1)
    
    def _flip_horizontal(self, grid: np.ndarray) -> np.ndarray:
        """Flip grid horizontally."""
        return np.fliplr(grid)
    
    def _flip_vertical(self, grid: np.ndarray) -> np.ndarray:
        """Flip grid vertically."""
        return np.flipud(grid)
    
    def _fill_enclosed(self, grid: np.ndarray) -> np.ndarray:
        """Fill enclosed regions with a color."""
        result = grid.copy()
        # Simple: fill any 0s surrounded by non-zeros
        for i in range(1, self.grid_size - 1):
            for j in range(1, self.grid_size - 1):
                if grid[i, j] == 0:
                    neighbors = [
                        grid[i-1, j], grid[i+1, j],
                        grid[i, j-1], grid[i, j+1]
                    ]
                    if all(n > 0 for n in neighbors):
                        result[i, j] = max(neighbors)
        return result
    
    def _mark_corners(self, grid: np.ndarray) -> np.ndarray:
        """Mark corners of colored regions."""
        result = grid.copy()
        mark_color = self.num_colors - 1
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if grid[i, j] > 0:
                    # Check if corner (2 adjacent empty, 2 adjacent filled)
                    neighbors = []
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                            neighbors.append(grid[ni, nj] > 0)
                        else:
                            neighbors.append(False)
                    if sum(neighbors) <= 2:
                        result[i, j] = mark_color
        return result
    
    def _expand_pattern(self, grid: np.ndarray) -> np.ndarray:
        """Expand colored cells by 1 in each direction."""
        result = grid.copy()
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if grid[i, j] > 0:
                    for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                            if result[ni, nj] == 0:
                                result[ni, nj] = grid[i, j]
        return result
    
    def _count_mark(self, grid: np.ndarray) -> np.ndarray:
        """Count objects and mark with count color."""
        result = grid.copy()
        # Count distinct colored regions
        colors = np.unique(grid[grid > 0])
        count = len(colors)
        # Mark top-left with count (mod num_colors)
        result[0, 0] = count % self.num_colors
        return result
    
    def _apply_transform(self, grid: np.ndarray, transform: str) -> np.ndarray:
        """Apply a transformation to the grid."""
        transform_map = {
            'color_swap': self._color_swap,
            'rotate_90': self._rotate_90,
            'flip_horizontal': self._flip_horizontal,
            'flip_vertical': self._flip_vertical,
            'fill_enclosed': self._fill_enclosed,
            'mark_corners': self._mark_corners,
            'expand_pattern': self._expand_pattern,
            'count_mark': self._count_mark,
        }
        return transform_map[transform](grid)
    
    def _generate_sample(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate a single input-output pair."""
        input_grid = self._random_grid()
        transform = self.rng.choice(self.transforms)
        output_grid = self._apply_transform(input_grid, transform)
        return input_grid, output_grid
    
    def _generate_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate all samples."""
        inputs = []
        outputs = []
        
        for _ in range(self.num_samples):
            inp, out = self._generate_sample()
            inputs.append(inp)
            outputs.append(out)
        
        return torch.tensor(np.array(inputs)), torch.tensor(np.array(outputs))
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.outputs[idx]
