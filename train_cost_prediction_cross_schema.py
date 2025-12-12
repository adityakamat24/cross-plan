"""
Pre-training script for QueryFormer on cost prediction task with cross-schema split.

Trains QueryFormer to predict execution time (regression task) using only
training schemas. Test schemas are held out for proper cross-schema evaluation.
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from .dataset_cross_schema import SpiderPlanDatasetCrossSchema, load_schema_split
from .model import QueryFormerCostModel
from .utils import Normalizer, q_error, set_seed


def train_epoch(model, dataloader, optimizer, criterion, device, normalizer):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    all_preds = []
    all_actuals = []

    for batch in tqdm(dataloader, desc='Training'):
        # Move to device
        x = batch['x'].to(device)
        attn_bias = batch['attn_bias'].to(device)
        rel_pos = batch['rel_pos'].to(device)
        heights = batch['heights'].to(device)
        labels = batch['label'].to(device)

        # Forward pass
        pred = model(x, attn_bias, rel_pos, heights).squeeze(-1)

        # Normalize labels for training
        labels_normalized = torch.tensor(
            normalizer.normalize_labels(labels.cpu().numpy()),
            dtype=torch.float32,
            device=device
        )

        # Compute loss
        loss = criterion(pred, labels_normalized)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.item()

        # Unnormalize predictions for Q-error
        pred_unnorm = normalizer.unnormalize_labels(pred.detach().cpu().numpy())
        all_preds.extend(pred_unnorm)
        all_actuals.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    q_metrics = q_error(all_preds, all_actuals)

    return avg_loss, q_metrics


def evaluate(model, dataloader, criterion, device, normalizer):
    """Evaluate model."""
    model.eval()

    total_loss = 0
    all_preds = []
    all_actuals = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            # Move to device
            x = batch['x'].to(device)
            attn_bias = batch['attn_bias'].to(device)
            rel_pos = batch['rel_pos'].to(device)
            heights = batch['heights'].to(device)
            labels = batch['label'].to(device)

            # Forward pass
            pred = model(x, attn_bias, rel_pos, heights).squeeze(-1)

            # Normalize labels
            labels_normalized = torch.tensor(
                normalizer.normalize_labels(labels.cpu().numpy()),
                dtype=torch.float32,
                device=device
            )

            # Compute loss
            loss = criterion(pred, labels_normalized)
            total_loss += loss.item()

            # Unnormalize predictions
            pred_unnorm = normalizer.unnormalize_labels(pred.cpu().numpy())
            all_preds.extend(pred_unnorm)
            all_actuals.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(dataloader)
    q_metrics = q_error(all_preds, all_actuals)

    return avg_loss, q_metrics


def main():
    parser = argparse.ArgumentParser(description='Pre-train QueryFormer on cost prediction (cross-schema)')

    # Data
    parser.add_argument('--data_file', type=str, default='data/spider_plan_variants.json',
                        help='Path to spider_plan_variants.json')
    parser.add_argument('--split_file', type=str, default='data/cross_schema_split.json',
                        help='Path to cross_schema_split.json')
    parser.add_argument('--max_nodes', type=int, default=30,
                        help='Maximum nodes in plan tree')

    # Model
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--num_layers', type=int, default=8,
                        help='Number of transformer layers')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--ffn_dim', type=int, default=512,
                        help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout rate')

    # Training
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation split ratio (from train schemas only)')

    # Output
    parser.add_argument('--output_dir', type=str, default='models/queryformer_pretrained_cross_schema_v1',
                        help='Output directory for checkpoints')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every N epochs')

    # Other
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of dataloader workers')

    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save args
    with open(os.path.join(args.output_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load schema split
    print("\n" + "=" * 80)
    print("Loading cross-schema split...")
    print("=" * 80)

    train_schemas, test_schemas = load_schema_split(args.split_file)
    print(f"Train schemas: {len(train_schemas)}")
    print(f"Test schemas: {len(test_schemas)} (HELD OUT - not used in training)")

    # Load dataset (ONLY train schemas!)
    print("\n" + "=" * 80)
    print("Loading dataset (train schemas only)...")
    print("=" * 80)

    dataset = SpiderPlanDatasetCrossSchema(
        data_file=args.data_file,
        max_nodes=args.max_nodes,
        normalize=True,
        schema_filter=train_schemas,  # Only use train schemas!
    )

    # Split dataset into train/val (both from train schemas)
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    print(f"\nDataset splits (from {len(train_schemas)} train schemas):")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val: {len(val_dataset)} samples")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    # Create model
    print("\n" + "=" * 80)
    print("Creating model...")
    print("=" * 80)

    model = QueryFormerCostModel(
        num_node_types=dataset.num_node_types,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ffn_dim=args.ffn_dim,
        max_nodes=args.max_nodes,
        dropout=args.dropout,
    )

    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {num_params:,}")

    # Create optimizer and loss
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    criterion = nn.MSELoss()

    # Create normalizer for labels
    normalizer = Normalizer(log_scale=True)

    # Initialize normalizer with training data
    print("\nInitializing label normalizer...")
    all_labels = []
    for batch in train_loader:
        all_labels.extend(batch['label'].numpy())
    normalizer.normalize_labels(all_labels)

    print(f"  Min: {normalizer.min_val:.4f}")
    print(f"  Max: {normalizer.max_val:.4f}")

    # Training loop
    print("\n" + "=" * 80)
    print("Training (on train schemas only)...")
    print("=" * 80)

    best_q_median = float('inf')
    history = {
        'train_loss': [],
        'train_q_median': [],
        'val_loss': [],
        'val_q_median': [],
    }

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 80)

        # Train
        train_loss, train_q_metrics = train_epoch(
            model, train_loader, optimizer, criterion, device, normalizer
        )

        # Validate
        val_loss, val_q_metrics = evaluate(
            model, val_loader, criterion, device, normalizer
        )

        # Log metrics
        print(f"\nResults:")
        print(f"  Train Loss: {train_loss:.4f} | Q-error median: {train_q_metrics['q_median']:.2f}")
        print(f"  Val Loss:   {val_loss:.4f} | Q-error median: {val_q_metrics['q_median']:.2f}")
        print(f"  Val Q-error: 90th={val_q_metrics['q_90']:.2f}, 95th={val_q_metrics['q_95']:.2f}, 99th={val_q_metrics['q_99']:.2f}")

        # Save history
        history['train_loss'].append(train_loss)
        history['train_q_median'].append(train_q_metrics['q_median'])
        history['val_loss'].append(val_loss)
        history['val_q_median'].append(val_q_metrics['q_median'])

        # Save best model
        if val_q_metrics['q_median'] < best_q_median:
            best_q_median = val_q_metrics['q_median']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_q_median': val_q_metrics['q_median'],
                'normalizer': normalizer,
                'vocab': {
                    'node_type_vocab': dataset.node_type_vocab,
                    'num_node_types': dataset.num_node_types,
                },
                'train_schemas': list(train_schemas),
                'test_schemas': list(test_schemas),
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"  -> Saved best model (Q-error median: {best_q_median:.2f})")

        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_q_median': val_q_metrics['q_median'],
                'normalizer': normalizer,
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt'))
            print(f"  -> Saved checkpoint at epoch {epoch}")

    # Save final model
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_q_median': val_q_metrics['q_median'],
        'normalizer': normalizer,
        'train_schemas': list(train_schemas),
        'test_schemas': list(test_schemas),
    }, os.path.join(args.output_dir, 'final_model.pt'))

    # Save training history
    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)
    print(f"\nBest validation Q-error median: {best_q_median:.2f}")
    print(f"Models saved to: {args.output_dir}")
    print(f"\nIMPORTANT: Test schemas ({len(test_schemas)}) were NOT used in training.")
    print("Use evaluate_cross_schema.py to evaluate on held-out test schemas.")


if __name__ == '__main__':
    main()
