"""Maze dataset generator with path solutions."""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional
from collections import deque


class MazeDataset(Dataset):
    """Generate mazes with shortest path solutions.
    
    Grid encoding:
        0: Empty/path
        1: Wall
        2: Start
        3: End
        4: Solution path (in target)
    """
    
    def __init__(
        self,
        num_samples: int = 1000,
        grid_size: int = 9,
        wall_density: float = 0.3,
        seed: Optional[int] = None,
    ):
        """
        Args:
            num_samples: Number of mazes to generate
            grid_size: Size of the maze grid
            wall_density: Fraction of cells that are walls
            seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.wall_density = wall_density
        
        self.rng = np.random.RandomState(seed)
        self.mazes, self.solutions = self._generate_all()
    
    def _find_path(self, maze: np.ndarray, start: tuple, end: tuple) -> Optional[list]:
        """BFS to find shortest path."""
        rows, cols = maze.shape
        visited = set()
        queue = deque([(start, [start])])
        visited.add(start)
        
        while queue:
            (r, c), path = queue.popleft()
            
            if (r, c) == end:
                return path
            
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < rows and 0 <= nc < cols and 
                    (nr, nc) not in visited and maze[nr, nc] != 1):
                    visited.add((nr, nc))
                    queue.append(((nr, nc), path + [(nr, nc)]))
        
        return None
    
    def _generate_maze(self) -> tuple[np.ndarray, np.ndarray]:
        """Generate a single maze with solution."""
        while True:
            # Create maze with random walls
            maze = np.zeros((self.grid_size, self.grid_size), dtype=np.int64)
            
            # Add walls
            num_walls = int(self.grid_size * self.grid_size * self.wall_density)
            wall_positions = self.rng.choice(
                self.grid_size * self.grid_size, 
                size=num_walls, 
                replace=False
            )
            for pos in wall_positions:
                maze[pos // self.grid_size, pos % self.grid_size] = 1
            
            # Place start and end
            empty_cells = list(zip(*np.where(maze == 0)))
            if len(empty_cells) < 2:
                continue
            
            self.rng.shuffle(empty_cells)
            start = empty_cells[0]
            end = empty_cells[-1]
            
            maze[start] = 2
            maze[end] = 3
            
            # Find path
            path = self._find_path(maze, start, end)
            if path is None:
                continue
            
            # Create solution with path marked
            solution = maze.copy()
            for r, c in path:
                if solution[r, c] == 0:
                    solution[r, c] = 4
            
            return maze, solution
    
    def _generate_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate all mazes."""
        mazes = []
        solutions = []
        
        for _ in range(self.num_samples):
            maze, solution = self._generate_maze()
            mazes.append(maze)
            solutions.append(solution)
        
        return torch.tensor(np.array(mazes)), torch.tensor(np.array(solutions))
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mazes[idx], self.solutions[idx]
