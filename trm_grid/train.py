"""Training script for TRM Grid models."""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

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


def train_epoch(model, loader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        
        # Reshape for loss: (batch * grid * grid, num_classes)
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = outputs_flat.argmax(dim=-1)
        correct += (preds == targets_flat).sum().item()
        total += targets_flat.numel()
    
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    grid_correct = 0
    grid_total = 0
    
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        
        outputs_flat = outputs.view(-1, outputs.size(-1))
        targets_flat = targets.view(-1)
        
        loss = criterion(outputs_flat, targets_flat)
        total_loss += loss.item()
        
        preds = outputs_flat.argmax(dim=-1)
        correct += (preds == targets_flat).sum().item()
        total += targets_flat.numel()
        
        # Full grid accuracy
        pred_grids = outputs.argmax(dim=-1)
        matches = (pred_grids == targets).view(targets.size(0), -1).all(dim=1)
        grid_correct += matches.sum().item()
        grid_total += targets.size(0)
    
    return {
        'loss': total_loss / len(loader),
        'cell_acc': correct / total,
        'grid_acc': grid_correct / grid_total,
    }


def main():
    parser = argparse.ArgumentParser(description='Train TRM Grid model')
    parser.add_argument('--task', type=str, default='sudoku', choices=['sudoku', 'maze', 'arc'])
    parser.add_argument('--core', type=str, default='mlp', choices=['mlp', 'mamba'])
    parser.add_argument('--steps', type=int, default=5, help='Number of refinement steps')
    parser.add_argument('--hidden', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--layers', type=int, default=4, help='Number of layers')
    parser.add_argument('--ternary', action='store_true', help='Use ternary weights')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--train-samples', type=int, default=5000)
    parser.add_argument('--val-samples', type=int, default=500)
    parser.add_argument('--output', type=str, default='outputs')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_ds = get_dataset(args.task, args.train_samples, seed=args.seed)
    val_ds = get_dataset(args.task, args.val_samples, seed=args.seed + 1)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    
    # Create model
    model = TRMModel(
        grid_size=9,
        num_classes=10,
        hidden_dim=args.hidden,
        num_layers=args.layers,
        num_steps=args.steps,
        core_type=args.core,
        ternary=args.ternary,
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    best_acc = 0
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        
        print(f"Epoch {epoch+1}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_metrics['loss']:.4f} Cell: {val_metrics['cell_acc']:.4f} Grid: {val_metrics['grid_acc']:.4f}")
        
        if val_metrics['grid_acc'] > best_acc:
            best_acc = val_metrics['grid_acc']
            torch.save({
                'model': model.state_dict(),
                'args': vars(args),
                'epoch': epoch,
                'best_acc': best_acc,
            }, output_dir / 'best_model.pt')
    
    print(f"\nBest validation grid accuracy: {best_acc:.4f}")
    torch.save({
        'model': model.state_dict(),
        'args': vars(args),
        'epoch': args.epochs,
        'best_acc': best_acc,
    }, output_dir / 'final_model.pt')


if __name__ == '__main__':
    main()
