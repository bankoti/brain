"""Sudoku dataset generator."""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional


class SudokuDataset(Dataset):
    """Generate Sudoku puzzles with solutions.
    
    Uses a simple backtracking solver to generate valid puzzles.
    """
    
    def __init__(
        self, 
        num_samples: int = 1000, 
        difficulty: float = 0.5,
        grid_size: int = 9,
        seed: Optional[int] = None,
    ):
        """
        Args:
            num_samples: Number of puzzles to generate
            difficulty: Fraction of cells to mask (0.0 to 0.8)
            grid_size: Must be 9 for standard Sudoku
            seed: Random seed for reproducibility
        """
        assert grid_size == 9, "Only 9x9 Sudoku supported"
        self.num_samples = num_samples
        self.difficulty = min(0.8, max(0.0, difficulty))
        self.grid_size = grid_size
        
        self.rng = np.random.RandomState(seed)
        self.puzzles, self.solutions = self._generate_all()
    
    def _is_valid(self, grid: np.ndarray, row: int, col: int, num: int) -> bool:
        """Check if placing num at (row, col) is valid."""
        # Check row
        if num in grid[row]:
            return False
        # Check column
        if num in grid[:, col]:
            return False
        # Check 3x3 box
        box_row, box_col = 3 * (row // 3), 3 * (col // 3)
        if num in grid[box_row:box_row+3, box_col:box_col+3]:
            return False
        return True
    
    def _solve(self, grid: np.ndarray) -> bool:
        """Solve Sudoku using backtracking."""
        for i in range(9):
            for j in range(9):
                if grid[i, j] == 0:
                    nums = list(range(1, 10))
                    self.rng.shuffle(nums)
                    for num in nums:
                        if self._is_valid(grid, i, j, num):
                            grid[i, j] = num
                            if self._solve(grid):
                                return True
                            grid[i, j] = 0
                    return False
        return True
    
    def _generate_puzzle(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate a single puzzle and solution."""
        # Generate solved grid
        grid = np.zeros((9, 9), dtype=np.int64)
        self._solve(grid)
        solution = grid.copy()
        
        # Remove cells based on difficulty
        num_remove = int(81 * self.difficulty)
        indices = list(range(81))
        self.rng.shuffle(indices)
        
        puzzle = solution.copy()
        for idx in indices[:num_remove]:
            puzzle[idx // 9, idx % 9] = 0
        
        return puzzle, solution
    
    def _generate_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate all puzzles."""
        puzzles = []
        solutions = []
        
        for _ in range(self.num_samples):
            puzzle, solution = self._generate_puzzle()
            puzzles.append(puzzle)
            solutions.append(solution)
        
        return torch.tensor(np.array(puzzles)), torch.tensor(np.array(solutions))
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.puzzles[idx], self.solutions[idx]
