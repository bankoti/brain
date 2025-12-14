"""Ablation studies for TRM Grid models."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from itertools import product
from typing import Dict, Any, List


def run_experiment(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """Run a single training experiment."""
    cmd = [
        sys.executable, '-m', 'trm_grid.train',
        '--task', config['task'],
        '--core', config['core'],
        '--steps', str(config['steps']),
        '--hidden', str(config.get('hidden', 128)),
        '--layers', str(config.get('layers', 4)),
        '--epochs', str(config.get('epochs', 30)),
        '--train-samples', str(config.get('train_samples', 2000)),
        '--val-samples', str(config.get('val_samples', 500)),
        '--output', str(output_dir),
    ]
    
    if config.get('ternary', False):
        cmd.append('--ternary')
    
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return {'error': result.stderr}
    
    return {'success': True, 'output': result.stdout}


def ablation_core_type(base_config: Dict[str, Any], output_base: Path) -> List[Dict]:
    """Ablate over core types."""
    results = []
    for core in ['mlp', 'mamba']:
        config = {**base_config, 'core': core}
        output_dir = output_base / f"core_{core}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = run_experiment(config, output_dir)
        results.append({'config': config, 'result': result})
    return results


def ablation_num_steps(base_config: Dict[str, Any], output_base: Path) -> List[Dict]:
    """Ablate over number of refinement steps."""
    results = []
    for steps in [1, 3, 5, 7, 10]:
        config = {**base_config, 'steps': steps}
        output_dir = output_base / f"steps_{steps}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = run_experiment(config, output_dir)
        results.append({'config': config, 'result': result})
    return results


def ablation_ternary(base_config: Dict[str, Any], output_base: Path) -> List[Dict]:
    """Ablate ternary vs full precision weights."""
    results = []
    for ternary in [False, True]:
        config = {**base_config, 'ternary': ternary}
        output_dir = output_base / f"ternary_{ternary}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = run_experiment(config, output_dir)
        results.append({'config': config, 'result': result})
    return results


def ablation_task(base_config: Dict[str, Any], output_base: Path) -> List[Dict]:
    """Ablate over different tasks."""
    results = []
    for task in ['sudoku', 'maze', 'arc']:
        config = {**base_config, 'task': task}
        output_dir = output_base / f"task_{task}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = run_experiment(config, output_dir)
        results.append({'config': config, 'result': result})
    return results


def full_ablation(base_config: Dict[str, Any], output_base: Path) -> List[Dict]:
    """Run full ablation over all combinations."""
    results = []
    
    tasks = ['sudoku', 'maze', 'arc']
    cores = ['mlp', 'mamba']
    steps_list = [3, 5, 7]
    ternary_list = [False, True]
    
    for task, core, steps, ternary in product(tasks, cores, steps_list, ternary_list):
        config = {
            **base_config,
            'task': task,
            'core': core,
            'steps': steps,
            'ternary': ternary,
        }
        
        name = f"{task}_{core}_s{steps}_t{int(ternary)}"
        output_dir = output_base / name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        result = run_experiment(config, output_dir)
        results.append({'name': name, 'config': config, 'result': result})
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run ablation studies')
    parser.add_argument('--vary', type=str, required=True,
                       choices=['core_type', 'num_steps', 'ternary', 'task', 'full'],
                       help='What to ablate')
    parser.add_argument('--task', type=str, default='sudoku')
    parser.add_argument('--core', type=str, default='mlp')
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--output', type=str, default='ablations')
    args = parser.parse_args()
    
    base_config = {
        'task': args.task,
        'core': args.core,
        'steps': args.steps,
        'epochs': args.epochs,
    }
    
    output_base = Path(args.output) / args.vary
    output_base.mkdir(parents=True, exist_ok=True)
    
    ablation_funcs = {
        'core_type': ablation_core_type,
        'num_steps': ablation_num_steps,
        'ternary': ablation_ternary,
        'task': ablation_task,
        'full': full_ablation,
    }
    
    results = ablation_funcs[args.vary](base_config, output_base)
    
    # Save summary
    with open(output_base / 'summary.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\nAblation complete. Results saved to {output_base}")


if __name__ == '__main__':
    main()
