"""Tests for model components."""

import pytest
import torch

from trm_grid.models import TRMModel, MLPCore, MambaCore, TernaryLinear, get_core
from trm_grid.models.ternary import ternary_quantize


class TestTernaryLinear:
    def test_ternary_quantize(self):
        weights = torch.tensor([-1.0, -0.3, 0.0, 0.3, 1.0])
        quantized = ternary_quantize(weights, threshold=0.5)
        # Values should be -1, 0, or 1
        assert set(quantized.unique().tolist()).issubset({-1.0, 0.0, 1.0})
    
    def test_ternary_linear_forward(self):
        layer = TernaryLinear(16, 32)
        x = torch.randn(4, 16)
        out = layer(x)
        assert out.shape == (4, 32)
    
    def test_ternary_linear_no_bias(self):
        layer = TernaryLinear(16, 32, bias=False)
        assert layer.bias is None
        x = torch.randn(4, 16)
        out = layer(x)
        assert out.shape == (4, 32)
    
    def test_ternary_linear_gradient(self):
        layer = TernaryLinear(16, 32)
        x = torch.randn(4, 16, requires_grad=True)
        out = layer(x)
        loss = out.sum()
        loss.backward()
        assert layer.weight.grad is not None
        assert x.grad is not None


class TestMLPCore:
    def test_forward(self):
        core = MLPCore(hidden_dim=64)
        x = torch.randn(2, 10, 64)
        out = core(x)
        assert out.shape == x.shape
    
    def test_ternary_mode(self):
        core = MLPCore(hidden_dim=64, ternary=True)
        x = torch.randn(2, 10, 64)
        out = core(x)
        assert out.shape == x.shape
    
    def test_residual_connection(self):
        core = MLPCore(hidden_dim=64)
        x = torch.randn(2, 10, 64)
        out = core(x)
        # Output should be different from input (residual + transformation)
        assert not torch.allclose(out, x)


class TestMambaCore:
    def test_forward(self):
        core = MambaCore(hidden_dim=64)
        x = torch.randn(2, 10, 64)
        out = core(x)
        assert out.shape == x.shape
    
    def test_ternary_mode(self):
        core = MambaCore(hidden_dim=64, ternary=True)
        x = torch.randn(2, 10, 64)
        out = core(x)
        assert out.shape == x.shape
    
    def test_different_seq_lengths(self):
        core = MambaCore(hidden_dim=64)
        for seq_len in [5, 10, 20]:
            x = torch.randn(2, seq_len, 64)
            out = core(x)
            assert out.shape == x.shape


class TestGetCore:
    def test_get_mlp(self):
        core = get_core('mlp', hidden_dim=64)
        assert isinstance(core, MLPCore)
    
    def test_get_mamba(self):
        core = get_core('mamba', hidden_dim=64)
        assert isinstance(core, MambaCore)
    
    def test_invalid_core(self):
        with pytest.raises(ValueError):
            get_core('invalid', hidden_dim=64)


class TestTRMModel:
    def test_forward_basic(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3)
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    def test_forward_with_intermediates(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3)
        x = torch.randint(0, 10, (2, 9, 9))
        out, intermediates = model(x, return_intermediates=True)
        assert out.shape == (2, 9, 9, 10)
        assert len(intermediates) == 3
        for inter in intermediates:
            assert inter.shape == (2, 9, 9, 10)
    
    def test_variable_steps(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=5)
        x = torch.randint(0, 10, (2, 9, 9))
        
        out3 = model(x, num_steps=3)
        out5 = model(x, num_steps=5)
        
        assert out3.shape == out5.shape
        # Different number of steps should give different outputs
        assert not torch.allclose(out3, out5)
    
    def test_mamba_core(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3, core_type='mamba')
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    def test_ternary_weights(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3, ternary=True)
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    def test_predict(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3)
        x = torch.randint(0, 10, (2, 9, 9))
        pred = model.predict(x)
        assert pred.shape == (2, 9, 9)
        assert pred.dtype == torch.int64
    
    def test_unshared_weights(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3, share_weights=False)
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        assert out.shape == (2, 9, 9, 10)
    
    def test_gradient_flow(self):
        model = TRMModel(grid_size=9, hidden_dim=64, num_steps=3)
        x = torch.randint(0, 10, (2, 9, 9))
        out = model(x)
        loss = out.sum()
        loss.backward()
        
        # Check gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
