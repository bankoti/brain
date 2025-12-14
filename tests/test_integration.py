"""Integration tests for training and evaluation."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from trm_grid.models import TRMModel
from trm_grid.tasks import SudokuDataset, MazeDataset, ARCLikeDataset


class TestTrainingLoop:
    """Test that models can be trained end-to-end."""
    
    def test_sudoku_training_step(self):
        model = TRMModel(grid_size=9, hidden_dim=32, num_steps=2, num_layers=2)
        ds = SudokuDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        inputs, targets = next(iter(loader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_maze_training_step(self):
        model = TRMModel(grid_size=9, hidden_dim=32, num_steps=2, num_layers=2)
        ds = MazeDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        inputs, targets = next(iter(loader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_arc_training_step(self):
        model = TRMModel(grid_size=9, hidden_dim=32, num_steps=2, num_layers=2)
        ds = ARCLikeDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        inputs, targets = next(iter(loader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_mamba_training_step(self):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=2, 
            num_layers=2, core_type='mamba'
        )
        ds = SudokuDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        inputs, targets = next(iter(loader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0
    
    def test_ternary_training_step(self):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=2,
            num_layers=2, ternary=True
        )
        ds = SudokuDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()
        
        model.train()
        inputs, targets = next(iter(loader))
        
        optimizer.zero_grad()
        outputs = model(inputs)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        assert loss.item() > 0


class TestEvaluation:
    """Test evaluation functionality."""
    
    @torch.no_grad()
    def test_evaluation_metrics(self):
        model = TRMModel(grid_size=9, hidden_dim=32, num_steps=2, num_layers=2)
        ds = SudokuDataset(num_samples=8, seed=42)
        loader = DataLoader(ds, batch_size=4)
        
        model.eval()
        
        total_correct = 0
        total_cells = 0
        
        for inputs, targets in loader:
            outputs = model(inputs)
            preds = outputs.argmax(dim=-1)
            
            total_correct += (preds == targets).sum().item()
            total_cells += targets.numel()
        
        accuracy = total_correct / total_cells
        assert 0 <= accuracy <= 1
    
    @torch.no_grad()
    def test_intermediate_outputs(self):
        model = TRMModel(grid_size=9, hidden_dim=32, num_steps=3, num_layers=2)
        ds = SudokuDataset(num_samples=4, seed=42)
        
        inputs, targets = ds[0:4]
        inputs = torch.stack([ds[i][0] for i in range(4)])
        
        model.eval()
        outputs, intermediates = model(inputs, return_intermediates=True)
        
        assert len(intermediates) == 3
        for i, inter in enumerate(intermediates):
            assert inter.shape == outputs.shape


class TestModelConfigurations:
    """Test various model configurations work correctly."""
    
    @pytest.mark.parametrize("core_type", ["mlp", "mamba"])
    def test_core_types(self, core_type):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=2,
            num_layers=2, core_type=core_type
        )
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    @pytest.mark.parametrize("num_steps", [1, 3, 5, 10])
    def test_step_counts(self, num_steps):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=num_steps, num_layers=2
        )
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    @pytest.mark.parametrize("ternary", [True, False])
    def test_ternary_option(self, ternary):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=2,
            num_layers=2, ternary=ternary
        )
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    @pytest.mark.parametrize("share_weights", [True, False])
    def test_weight_sharing(self, share_weights):
        model = TRMModel(
            grid_size=9, hidden_dim=32, num_steps=3,
            num_layers=2, share_weights=share_weights
        )
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
