"""Evaluation harness for TRM Grid models."""

import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any

from trm_grid.models import TRMModel
from trm_grid.tasks import SudokuDataset, MazeDataset, ARCLikeDataset


def get_dataset(task: str, num_samples: int, **kwargs):
    """Get dataset by task name."""
    datasets = {
        'sudoku': SudokuDataset,
        'maze': MazeDataset,
        'arc': ARCLikeDataset,
    }
    return datasets[task](num_samples=num_samples, **kwargs)


@torch.no_grad()
def evaluate_model(
    model: TRMModel,
    loader: DataLoader,
    device: torch.device,
    num_steps_list: list = None,
) -> Dict[str, Any]:
    """Comprehensive evaluation of model.
    
    Args:
        model: TRM model to evaluate
        loader: Data loader
        device: Device to use
        num_steps_list: List of step counts to evaluate (for step ablation)
    
    Returns:
        Dictionary of metrics
    """
    model.eval()
    criterion = nn.CrossEntropyLoss()
    
    if num_steps_list is None:
        num_steps_list = [model.num_steps]
    
    results = {}
    
    for num_steps in num_steps_list:
        total_loss = 0
        cell_correct = 0
        cell_total = 0
        grid_correct = 0
        grid_total = 0
        
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs, num_steps=num_steps)
            
            outputs_flat = outputs.view(-1, outputs.size(-1))
            targets_flat = targets.view(-1)
            
            loss = criterion(outputs_flat, targets_flat)
            total_loss += loss.item()
            
            preds = outputs_flat.argmax(dim=-1)
            cell_correct += (preds == targets_flat).sum().item()
            cell_total += targets_flat.numel()
            
            pred_grids = outputs.argmax(dim=-1)
            matches = (pred_grids == targets).view(targets.size(0), -1).all(dim=1)
            grid_correct += matches.sum().item()
            grid_total += targets.size(0)
        
        results[f'steps_{num_steps}'] = {
            'loss': total_loss / len(loader),
            'cell_accuracy': cell_correct / cell_total,
            'grid_accuracy': grid_correct / grid_total,
            'num_steps': num_steps,
        }
    
    return results


def evaluate_intermediate_steps(
    model: TRMModel,
    loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate accuracy at each intermediate refinement step."""
    model.eval()
    
    step_metrics = {i: {'correct': 0, 'total': 0} for i in range(model.num_steps)}
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        _, intermediates = model(inputs, return_intermediates=True)
        
        for i, inter_out in enumerate(intermediates):
            preds = inter_out.argmax(dim=-1)
            matches = (preds == targets).view(targets.size(0), -1).all(dim=1)
            step_metrics[i]['correct'] += matches.sum().item()
            step_metrics[i]['total'] += targets.size(0)
    
    return {
        f'step_{i}': m['correct'] / m['total'] 
        for i, m in step_metrics.items()
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate TRM Grid model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--task', type=str, default=None, help='Override task from checkpoint')
    parser.add_argument('--test-samples', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--step-ablation', action='store_true', help='Evaluate at different step counts')
    parser.add_argument('--intermediate', action='store_true', help='Evaluate intermediate steps')
    parser.add_argument('--output', type=str, default=None, help='Output JSON file')
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    ckpt_args = checkpoint['args']
    
    task = args.task or ckpt_args['task']
    
    # Create model
    model = TRMModel(
        grid_size=9,
        num_classes=10,
        hidden_dim=ckpt_args['hidden'],
        num_layers=ckpt_args['layers'],
        num_steps=ckpt_args['steps'],
        core_type=ckpt_args['core'],
        ternary=ckpt_args.get('ternary', False),
    ).to(device)
    model.load_state_dict(checkpoint['model'])
    
    # Create test dataset
    test_ds = get_dataset(task, args.test_samples, seed=args.seed)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    
    print(f"Evaluating on {task} with {args.test_samples} samples")
    print(f"Model: core={ckpt_args['core']}, steps={ckpt_args['steps']}, ternary={ckpt_args.get('ternary', False)}")
    
    results = {'task': task, 'checkpoint': args.checkpoint}
    
    # Main evaluation
    if args.step_ablation:
        step_counts = [1, 2, 3, 5, 7, 10]
        metrics = evaluate_model(model, test_loader, device, step_counts)
    else:
        metrics = evaluate_model(model, test_loader, device)
    
    results['metrics'] = metrics
    
    # Intermediate step evaluation
    if args.intermediate:
        inter_metrics = evaluate_intermediate_steps(model, test_loader, device)
        results['intermediate'] = inter_metrics
    
    # Print results
    print("\nResults:")
    for key, val in metrics.items():
        print(f"  {key}: cell_acc={val['cell_accuracy']:.4f}, grid_acc={val['grid_accuracy']:.4f}")
    
    if args.intermediate:
        print("\nIntermediate step accuracy:")
        for key, val in results['intermediate'].items():
            print(f"  {key}: {val:.4f}")
    
    # Save results
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
