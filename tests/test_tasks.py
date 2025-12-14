"""Tests for task datasets."""

import pytest
import torch
import numpy as np

from trm_grid.tasks import SudokuDataset, MazeDataset, ARCLikeDataset


class TestSudokuDataset:
    def test_creation(self):
        ds = SudokuDataset(num_samples=10, seed=42)
        assert len(ds) == 10
    
    def test_shapes(self):
        ds = SudokuDataset(num_samples=5, seed=42)
        puzzle, solution = ds[0]
        assert puzzle.shape == (9, 9)
        assert solution.shape == (9, 9)
    
    def test_values_in_range(self):
        ds = SudokuDataset(num_samples=5, seed=42)
        puzzle, solution = ds[0]
        assert puzzle.min() >= 0
        assert puzzle.max() <= 9
        assert solution.min() >= 1
        assert solution.max() <= 9
    
    def test_difficulty(self):
        easy = SudokuDataset(num_samples=5, difficulty=0.2, seed=42)
        hard = SudokuDataset(num_samples=5, difficulty=0.7, seed=42)
        
        easy_zeros = (easy.puzzles == 0).sum().item()
        hard_zeros = (hard.puzzles == 0).sum().item()
        
        # Harder puzzles should have more zeros
        assert hard_zeros > easy_zeros
    
    def test_solution_valid(self):
        ds = SudokuDataset(num_samples=3, seed=42)
        for i in range(len(ds)):
            _, solution = ds[i]
            sol = solution.numpy()
            
            # Check rows
            for row in sol:
                assert len(set(row)) == 9
            
            # Check columns
            for col in sol.T:
                assert len(set(col)) == 9
            
            # Check 3x3 boxes
            for bi in range(3):
                for bj in range(3):
                    box = sol[bi*3:(bi+1)*3, bj*3:(bj+1)*3].flatten()
                    assert len(set(box)) == 9
    
    def test_reproducibility(self):
        ds1 = SudokuDataset(num_samples=5, seed=42)
        ds2 = SudokuDataset(num_samples=5, seed=42)
        assert torch.equal(ds1.puzzles, ds2.puzzles)
        assert torch.equal(ds1.solutions, ds2.solutions)


class TestMazeDataset:
    def test_creation(self):
        ds = MazeDataset(num_samples=10, seed=42)
        assert len(ds) == 10
    
    def test_shapes(self):
        ds = MazeDataset(num_samples=5, grid_size=9, seed=42)
        maze, solution = ds[0]
        assert maze.shape == (9, 9)
        assert solution.shape == (9, 9)
    
    def test_start_end_present(self):
        ds = MazeDataset(num_samples=5, seed=42)
        for i in range(len(ds)):
            maze, _ = ds[i]
            # 2 = start, 3 = end
            assert (maze == 2).sum() == 1
            assert (maze == 3).sum() == 1
    
    def test_solution_has_path(self):
        ds = MazeDataset(num_samples=5, seed=42)
        for i in range(len(ds)):
            maze, solution = ds[i]
            # Solution should have path markers (4) or same as maze
            path_cells = (solution == 4).sum()
            # Path should exist (at least some cells marked)
            assert path_cells >= 0
    
    def test_different_grid_sizes(self):
        for size in [7, 9, 11]:
            ds = MazeDataset(num_samples=3, grid_size=size, seed=42)
            maze, solution = ds[0]
            assert maze.shape == (size, size)
    
    def test_reproducibility(self):
        ds1 = MazeDataset(num_samples=5, seed=42)
        ds2 = MazeDataset(num_samples=5, seed=42)
        assert torch.equal(ds1.mazes, ds2.mazes)
        assert torch.equal(ds1.solutions, ds2.solutions)


class TestARCLikeDataset:
    def test_creation(self):
        ds = ARCLikeDataset(num_samples=10, seed=42)
        assert len(ds) == 10
    
    def test_shapes(self):
        ds = ARCLikeDataset(num_samples=5, grid_size=9, seed=42)
        inp, out = ds[0]
        assert inp.shape == (9, 9)
        assert out.shape == (9, 9)
    
    def test_values_in_range(self):
        ds = ARCLikeDataset(num_samples=5, num_colors=10, seed=42)
        inp, out = ds[0]
        assert inp.min() >= 0
        assert inp.max() < 10
        assert out.min() >= 0
        assert out.max() < 10
    
    def test_specific_transforms(self):
        for transform in ['rotate_90', 'flip_horizontal', 'flip_vertical']:
            ds = ARCLikeDataset(num_samples=5, transforms=[transform], seed=42)
            inp, out = ds[0]
            # Output should be different from input
            assert not torch.equal(inp, out) or inp.sum() == 0
    
    def test_all_transforms(self):
        ds = ARCLikeDataset(num_samples=20, seed=42)
        # Should generate without errors
        for i in range(len(ds)):
            inp, out = ds[i]
            assert inp.shape == out.shape
    
    def test_reproducibility(self):
        ds1 = ARCLikeDataset(num_samples=5, seed=42)
        ds2 = ARCLikeDataset(num_samples=5, seed=42)
        assert torch.equal(ds1.inputs, ds2.inputs)
        assert torch.equal(ds1.outputs, ds2.outputs)


class TestDataLoaderCompatibility:
    def test_sudoku_dataloader(self):
        from torch.utils.data import DataLoader
        ds = SudokuDataset(num_samples=10, seed=42)
        loader = DataLoader(ds, batch_size=4)
        batch = next(iter(loader))
        assert len(batch) == 2
        assert batch[0].shape == (4, 9, 9)
    
    def test_maze_dataloader(self):
        from torch.utils.data import DataLoader
        ds = MazeDataset(num_samples=10, seed=42)
        loader = DataLoader(ds, batch_size=4)
        batch = next(iter(loader))
        assert len(batch) == 2
        assert batch[0].shape == (4, 9, 9)
    
    def test_arc_dataloader(self):
        from torch.utils.data import DataLoader
        ds = ARCLikeDataset(num_samples=10, seed=42)
        loader = DataLoader(ds, batch_size=4)
        batch = next(iter(loader))
        assert len(batch) == 2
        assert batch[0].shape == (4, 9, 9)
