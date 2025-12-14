# TRM Grid Refinement

A PyTorch implementation of Think-Refine-Memory (TRM)-like recursive refinement over grid states, with pluggable core modules and ternary weight support.

## Features

- **Recursive Refinement Loop**: Iteratively refines grid states through multiple passes
- **Pluggable Cores**: Swap between Mamba blocks or MLP cores
- **Ternary Weights**: Optional -1/0/+1 quantized Linear layers
- **Tasks**: Sudoku, Maze solving, ARC-like grid transforms
- **Eval Harness**: Comprehensive evaluation with ablation support

## Installation

```bash
pip install -e .
```

## Quick Start (One-Command Reproduction)

```bash
# Run all experiments with default settings
python -m trm_grid.run_all

# Or run individual components:
python -m trm_grid.train --task sudoku --core mlp --steps 5
python -m trm_grid.train --task maze --core mamba --ternary
python -m trm_grid.eval --checkpoint outputs/model.pt
```

## Project Structure

```
trm_grid/
├── models/
│   ├── core.py          # MLP and Mamba core modules
│   ├── ternary.py       # Ternary weight Linear layers
│   └── trm.py           # Main TRM refinement model
├── tasks/
│   ├── sudoku.py        # Sudoku dataset generator
│   ├── maze.py          # Maze dataset generator
│   └── arc_like.py      # ARC-like grid transform generator
├── eval.py              # Evaluation harness
├── train.py             # Training script
├── run_all.py           # One-command reproduction
└── ablations.py         # Ablation studies
```

## Usage Examples

### Training
```python
from trm_grid.models import TRMModel
from trm_grid.tasks import SudokuDataset

model = TRMModel(grid_size=9, hidden_dim=128, core_type='mlp', num_steps=5)
dataset = SudokuDataset(num_samples=1000, difficulty=0.5)
```

### Ablations
```bash
python -m trm_grid.ablations --vary core_type --values mlp,mamba
python -m trm_grid.ablations --vary num_steps --values 1,3,5,10
python -m trm_grid.ablations --vary ternary --values true,false
```

## Tests

```bash
pytest tests/ -v
```

## License

MIT
