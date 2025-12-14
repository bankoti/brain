"""Task datasets for TRM Grid."""

from trm_grid.tasks.sudoku import SudokuDataset
from trm_grid.tasks.maze import MazeDataset
from trm_grid.tasks.arc_like import ARCLikeDataset

__all__ = ["SudokuDataset", "MazeDataset", "ARCLikeDataset"]
