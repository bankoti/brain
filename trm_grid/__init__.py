"""TRM Grid Refinement - Recursive refinement over grid states."""

from trm_grid.models import TRMModel, MLPCore, MambaCore, TernaryLinear
from trm_grid.tasks import SudokuDataset, MazeDataset, ARCLikeDataset

__version__ = "0.1.0"
__all__ = [
    "TRMModel",
    "MLPCore", 
    "MambaCore",
    "TernaryLinear",
    "SudokuDataset",
    "MazeDataset", 
    "ARCLikeDataset",
]
