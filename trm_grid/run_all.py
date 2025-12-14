"""One-command reproduction script."""

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list, desc: str):
    """Run a command and print status."""
    print(f"\n{'='*60}")
    print(f"Running: {desc}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Warning: {desc} failed with code {result.returncode}")
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description='Run all experiments')
    parser.add_argument('--quick', action='store_true', help='Quick run with fewer samples/epochs')
    parser.add_argument('--skip-ablations', action='store_true', help='Skip ablation studies')
    parser.add_argument('--output', type=str, default='outputs')
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    epochs = 10 if args.quick else 50
    train_samples = 1000 if args.quick else 5000
    
    # Train on each task with MLP core
    tasks = ['sudoku', 'maze', 'arc']
    for task in tasks:
        run_cmd([
            sys.executable, '-m', 'trm_grid.train',
            '--task', task,
            '--core', 'mlp',
            '--steps', '5',
            '--epochs', str(epochs),
            '--train-samples', str(train_samples),
            '--output', str(output_dir / f'{task}_mlp'),
        ], f"Training MLP on {task}")
    
    # Train with Mamba core on Sudoku
    run_cmd([
        sys.executable, '-m', 'trm_grid.train',
        '--task', 'sudoku',
        '--core', 'mamba',
        '--steps', '5',
        '--epochs', str(epochs),
        '--train-samples', str(train_samples),
        '--output', str(output_dir / 'sudoku_mamba'),
    ], "Training Mamba on Sudoku")
    
    # Train with ternary weights
    run_cmd([
        sys.executable, '-m', 'trm_grid.train',
        '--task', 'sudoku',
        '--core', 'mlp',
        '--steps', '5',
        '--ternary',
        '--epochs', str(epochs),
        '--train-samples', str(train_samples),
        '--output', str(output_dir / 'sudoku_ternary'),
    ], "Training with ternary weights")
    
    # Evaluate best model
    best_model = output_dir / 'sudoku_mlp' / 'best_model.pt'
    if best_model.exists():
        run_cmd([
            sys.executable, '-m', 'trm_grid.eval',
            '--checkpoint', str(best_model),
            '--step-ablation',
            '--intermediate',
            '--output', str(output_dir / 'eval_results.json'),
        ], "Evaluating best model")
    
    # Run ablations
    if not args.skip_ablations:
        run_cmd([
            sys.executable, '-m', 'trm_grid.ablations',
            '--vary', 'num_steps',
            '--task', 'sudoku',
            '--epochs', str(epochs // 2),
            '--output', str(output_dir / 'ablations'),
        ], "Running step count ablation")
    
    print(f"\n{'='*60}")
    print("All experiments complete!")
    print(f"Results saved to: {output_dir}")
    print('='*60)


if __name__ == '__main__':
    main()
