"""Training script for shape key prediction model.

This module provides the training loop, checkpointing, and CLI interface.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from tqdm import tqdm

from .dataset import ShapeKeyDataset, create_dataloader
from .losses import LossConfig, ShapeKeyLoss, create_loss_function
from .model import ShapeKeyPredictor, create_model


@dataclass
class TrainConfig:
    """Training configuration.

    Attributes:
        data_dir: Directory containing training data (.npz files)
        out_dir: Output directory for checkpoints and logs
        epochs: Number of training epochs
        batch_size: Batch size (usually 1 for full mesh)
        lr: Learning rate
        weight_decay: Weight decay for optimizer
        model_type: Model architecture ("mlp" or "gcn")
        hidden_dim: Hidden dimension
        n_layers: Number of layers
        use_global_context: Use global context in MLP
        weight_data: Data loss weight
        weight_laplacian: Laplacian smoothness weight
        weight_edge: Edge length loss weight
        scheduler: LR scheduler type ("cosine" or "plateau")
        seed: Random seed
        save_every: Save checkpoint every N epochs
        log_every: Log every N batches
    """
    data_dir: str = "data/npz"
    out_dir: str = "runs/run1"
    epochs: int = 50
    batch_size: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_type: str = "mlp"
    hidden_dim: int = 256
    n_layers: int = 4
    use_global_context: bool = True
    weight_data: float = 1.0
    weight_laplacian: float = 0.1
    weight_edge: float = 0.01
    scheduler: str = "cosine"
    seed: int = 42
    save_every: int = 10
    log_every: int = 10


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_logging(out_dir: Path) -> logging.Logger:
    """Setup logging to file and console."""
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(message)s', datefmt='%H:%M:%S')
    console_handler.setFormatter(console_format)

    # File handler
    file_handler = logging.FileHandler(out_dir / "train.log")
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_format)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    config: TrainConfig,
    path: Path,
    is_best: bool = False,
) -> None:
    """Save training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': asdict(config),
    }
    torch.save(checkpoint, path)

    if is_best:
        best_path = path.parent / "best.pt"
        torch.save(checkpoint, best_path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict:
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return checkpoint


def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: ShapeKeyLoss,
    device: torch.device,
    epoch: int,
    logger: logging.Logger,
    log_every: int = 10,
) -> Dict[str, float]:
    """Train for one epoch.

    Returns:
        Dictionary of average losses for the epoch
    """
    model.train()
    total_losses = {}
    n_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}", leave=False)

    for batch_idx, batch in enumerate(pbar):
        # Move to device
        features = batch['features'].to(device)
        target_deltas = batch['deltas'].to(device)
        vertices = batch['vertices'].to(device)
        edges = batch['edges'][0].to(device)  # Same edges for all samples in batch

        # Forward pass
        optimizer.zero_grad()
        pred_deltas = model(features)

        # Compute loss
        loss, losses = loss_fn(pred_deltas, target_deltas, vertices, edges)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Accumulate losses
        for k, v in losses.items():
            total_losses[k] = total_losses.get(k, 0) + v
        n_batches += 1

        # Update progress bar
        pbar.set_postfix({'loss': f"{losses['total']:.4f}"})

        # Log
        if (batch_idx + 1) % log_every == 0:
            logger.debug(f"  Batch {batch_idx + 1}: loss={losses['total']:.6f}")

    # Average losses
    avg_losses = {k: v / n_batches for k, v in total_losses.items()}

    return avg_losses


def validate(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    loss_fn: ShapeKeyLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Validate model.

    Returns:
        Dictionary of average validation losses
    """
    model.eval()
    total_losses = {}
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            features = batch['features'].to(device)
            target_deltas = batch['deltas'].to(device)
            vertices = batch['vertices'].to(device)
            edges = batch['edges'][0].to(device)

            pred_deltas = model(features)
            _, losses = loss_fn(pred_deltas, target_deltas, vertices, edges)

            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0) + v
            n_batches += 1

    avg_losses = {k: v / n_batches for k, v in total_losses.items()}

    return avg_losses


def train(config: TrainConfig) -> None:
    """Main training function."""
    # Setup
    set_seed(config.seed)

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(out_dir)
    logger.info(f"Training configuration: {asdict(config)}")

    # Save config
    with open(out_dir / "config.json", 'w') as f:
        json.dump(asdict(config), f, indent=2)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # Load dataset
    logger.info(f"Loading dataset from {config.data_dir}...")
    dataloader, dataset = create_dataloader(
        config.data_dir,
        batch_size=config.batch_size,
        shuffle=True,
        cache_in_memory=True,  # Cache for faster training
    )

    n_vertices = dataset.metadata['n_vertices']
    n_morphs = dataset.metadata['n_morphs']
    input_dim = 6 if dataset.compute_laplacian else 3

    logger.info(f"Dataset: {len(dataset)} samples")
    logger.info(f"  Vertices: {n_vertices}, Morphs: {n_morphs}")

    # Create model
    model = create_model(
        n_shape_keys=n_morphs,
        model_type=config.model_type,
        input_dim=input_dim,
        hidden_dim=config.hidden_dim,
        n_layers=config.n_layers,
        use_global_context=config.use_global_context,
    )
    model = model.to(device)
    logger.info(f"Model: {config.model_type}, params={model.count_parameters():,}")

    # Loss function
    loss_fn = create_loss_function(
        weight_data=config.weight_data,
        weight_laplacian=config.weight_laplacian,
        weight_edge=config.weight_edge,
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # Scheduler
    if config.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=config.lr * 0.01)
    else:
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Save normalization params for inference
    denorm_params = dataset.get_denormalization_params()
    denorm_params['pos_mean'] = dataset.pos_mean.tolist()
    denorm_params['pos_std'] = dataset.pos_std.tolist()
    with open(out_dir / "normalization.json", 'w') as f:
        json.dump(denorm_params, f)

    # Training loop
    best_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    logger.info("Starting training...")

    for epoch in range(1, config.epochs + 1):
        # Train
        train_losses = train_epoch(
            model, dataloader, optimizer, loss_fn,
            device, epoch, logger, config.log_every
        )

        # Update scheduler
        if config.scheduler == "cosine":
            scheduler.step()
        else:
            scheduler.step(train_losses['total'])

        current_lr = optimizer.param_groups[0]['lr']

        # Log
        logger.info(
            f"Epoch {epoch}/{config.epochs}: "
            f"loss={train_losses['total']:.6f} "
            f"(data={train_losses['data']:.6f}, "
            f"lap={train_losses.get('laplacian', 0):.6f}, "
            f"edge={train_losses.get('edge', 0):.6f}) "
            f"lr={current_lr:.2e}"
        )

        history['train_loss'].append(train_losses['total'])

        # Save checkpoint
        is_best = train_losses['total'] < best_loss
        if is_best:
            best_loss = train_losses['total']

        if epoch % config.save_every == 0 or is_best:
            ckpt_path = out_dir / f"checkpoint_{epoch:04d}.pt"
            save_checkpoint(
                model, optimizer, epoch,
                train_losses['total'], config, ckpt_path, is_best
            )
            if is_best:
                logger.info(f"  New best model saved! loss={best_loss:.6f}")

    # Save final model
    final_path = out_dir / "final.pt"
    save_checkpoint(model, optimizer, config.epochs, train_losses['total'], config, final_path)

    # Save training history
    with open(out_dir / "history.json", 'w') as f:
        json.dump(history, f)

    logger.info(f"Training complete! Best loss: {best_loss:.6f}")
    logger.info(f"Output saved to: {out_dir}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Train shape key prediction model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data_dir", type=str, default="data/npz",
                        help="Directory containing training data")
    parser.add_argument("--out_dir", type=str, default="runs/run1",
                        help="Output directory")

    # Training
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of epochs")
    parser.add_argument("--batch", type=int, default=1,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-5,
                        help="Weight decay")

    # Model
    parser.add_argument("--model", type=str, default="mlp",
                        choices=["mlp", "gcn"], help="Model type")
    parser.add_argument("--hidden_dim", type=int, default=256,
                        help="Hidden dimension")
    parser.add_argument("--n_layers", type=int, default=4,
                        help="Number of layers")
    parser.add_argument("--no_global", action="store_true",
                        help="Disable global context (MLP only)")

    # Loss weights
    parser.add_argument("--w_data", type=float, default=1.0,
                        help="Data loss weight")
    parser.add_argument("--w_lap", type=float, default=0.1,
                        help="Laplacian smoothness weight")
    parser.add_argument("--w_edge", type=float, default=0.01,
                        help="Edge length loss weight")

    # Other
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "plateau"], help="LR scheduler")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--save_every", type=int, default=10,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--log_every", type=int, default=10,
                        help="Log every N batches")

    args = parser.parse_args()

    config = TrainConfig(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        weight_decay=args.weight_decay,
        model_type=args.model,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        use_global_context=not args.no_global,
        weight_data=args.w_data,
        weight_laplacian=args.w_lap,
        weight_edge=args.w_edge,
        scheduler=args.scheduler,
        seed=args.seed,
        save_every=args.save_every,
        log_every=args.log_every,
    )

    train(config)


if __name__ == "__main__":
    main()
