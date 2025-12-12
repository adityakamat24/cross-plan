"""
Fine-tuning script for QueryFormer on ranking task with cross-schema split.
Version 2: With learning rate warmup and cosine decay scheduler.

Loads pre-trained QueryFormer and fine-tunes on pairwise plan ranking
using only training schemas. Test schemas are held out for evaluation.
"""
import os
import argparse
import json
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from .dataset import SpiderRankingDataset
from .dataset_cross_schema import load_schema_split
from .lora_ranking import create_ranking_model_from_pretrained, get_trainable_params
from .utils import set_seed


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, min_lr_ratio=0.1):
    """
    Create a schedule with linear warmup and cosine decay.

    Args:
        optimizer: The optimizer
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps
        min_lr_ratio: Minimum learning rate as a ratio of initial lr (default 0.1 = 10%)
    """
    def lr_lambda(current_step):
        # Warmup phase
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine decay phase
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Scale to [min_lr_ratio, 1.0]
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return LambdaLR(optimizer, lr_lambda)


def train_epoch(model, dataloader, optimizer, criterion, device, scheduler=None):
    """Train for one epoch."""
    model.train()

    total_loss = 0
    correct = 0
    total = 0
    lrs = []

    for batch in tqdm(dataloader, desc='Training'):
        # Extract plan1 and plan2
        plan1_inputs = {
            'x': batch['plan1']['x'].to(device),
            'attn_bias': batch['plan1']['attn_bias'].to(device),
            'rel_pos': batch['plan1']['rel_pos'].to(device),
            'heights': batch['plan1']['heights'].to(device),
        }

        plan2_inputs = {
            'x': batch['plan2']['x'].to(device),
            'attn_bias': batch['plan2']['attn_bias'].to(device),
            'rel_pos': batch['plan2']['rel_pos'].to(device),
            'heights': batch['plan2']['heights'].to(device),
        }

        labels = batch['label'].to(device)

        # Forward pass
        logits = model(plan1_inputs, plan2_inputs).squeeze(-1)

        # Compute loss
        loss = criterion(logits, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        # Step scheduler after each batch
        if scheduler is not None:
            lrs.append(scheduler.get_last_lr()[0])
            scheduler.step()

        # Track metrics
        total_loss += loss.item()

        # Compute accuracy
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total
    avg_lr = sum(lrs) / len(lrs) if lrs else 0

    return avg_loss, accuracy, avg_lr


def evaluate(model, dataloader, criterion, device):
    """Evaluate model."""
    model.eval()

    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            # Extract plan1 and plan2
            plan1_inputs = {
                'x': batch['plan1']['x'].to(device),
                'attn_bias': batch['plan1']['attn_bias'].to(device),
                'rel_pos': batch['plan1']['rel_pos'].to(device),
                'heights': batch['plan1']['heights'].to(device),
            }

            plan2_inputs = {
                'x': batch['plan2']['x'].to(device),
                'attn_bias': batch['plan2']['attn_bias'].to(device),
                'rel_pos': batch['plan2']['rel_pos'].to(device),
                'heights': batch['plan2']['heights'].to(device),
            }

            labels = batch['label'].to(device)

            # Forward pass
            logits = model(plan1_inputs, plan2_inputs).squeeze(-1)

            # Compute loss
            loss = criterion(logits, labels)
            total_loss += loss.item()

            # Compute accuracy
            preds = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / len(dataloader)
    accuracy = correct / total

    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='Fine-tune QueryFormer on ranking (cross-schema) v2')

    # Data
    parser.add_argument('--train_data_file', type=str,
                        default='data/processed_tensors/spider_ranking_tensors_cross_schema_train.pt',
                        help='Path to train ranking tensors (train schemas only)')
    parser.add_argument('--split_file', type=str, default='data/cross_schema_split.json',
                        help='Path to cross_schema_split.json')

    # Pre-trained model
    parser.add_argument('--pretrained_model', type=str, required=True,
                        help='Path to pre-trained QueryFormer checkpoint')

    # Model
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Hidden dimension')
    parser.add_argument('--lora_rank', type=int, default=16,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=32,
                        help='LoRA alpha (scaling factor)')
    parser.add_argument('--lora_dropout', type=float, default=0.1,
                        help='LoRA dropout')
    parser.add_argument('--head_dropout', type=float, default=0.1,
                        help='Ranking head dropout')
    parser.add_argument('--full_finetune', action='store_true',
                        help='Full fine-tuning instead of LoRA (unfreezes encoder)')

    # Training
    parser.add_argument('--epochs', type=int, default=30,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0003,
                        help='Peak learning rate')
    parser.add_argument('--min_lr_ratio', type=float, default=0.1,
                        help='Minimum LR as ratio of peak (for cosine decay)')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup ratio (fraction of total steps)')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--val_split', type=float, default=0.1,
                        help='Validation split ratio')

    # Output
    parser.add_argument('--output_dir', type=str, default='models/queryformer_ranking_cross_schema_v2',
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

    # Load schema split info
    train_schemas, test_schemas = load_schema_split(args.split_file)
    print(f"\nCross-schema split:")
    print(f"  Train schemas: {len(train_schemas)}")
    print(f"  Test schemas: {len(test_schemas)} (HELD OUT)")

    # Load pre-trained model checkpoint to get vocab info
    print("\n" + "=" * 80)
    print("Loading pre-trained model...")
    print("=" * 80)

    checkpoint = torch.load(args.pretrained_model, map_location='cpu', weights_only=False)

    if 'vocab' in checkpoint:
        num_node_types = checkpoint['vocab']['num_node_types']
        print(f"Loaded vocabulary: {num_node_types} node types")
    else:
        print("Warning: No vocabulary in checkpoint, using default (50 types)")
        num_node_types = 50

    # Create ranking model from pre-trained
    model = create_ranking_model_from_pretrained(
        checkpoint_path=args.pretrained_model,
        num_node_types=num_node_types,
        hidden_dim=args.hidden_dim,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        freeze_encoder=not args.full_finetune,
    )

    model = model.to(device)

    # Load dataset (train schemas only - from pre-processed tensors)
    print("\n" + "=" * 80)
    print("Loading dataset (train schemas only)...")
    print("=" * 80)

    dataset = SpiderRankingDataset(args.train_data_file)

    # Split dataset
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )

    print(f"\nDataset splits:")
    print(f"  Train: {len(train_dataset)} pairs")
    print(f"  Val: {len(val_dataset)} pairs")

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

    # Create optimizer (only for trainable parameters)
    print("\n" + "=" * 80)
    print("Setting up training with LR scheduler...")
    print("=" * 80)

    trainable_params = get_trainable_params(model)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    # Calculate total training steps
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    # Create scheduler
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        min_lr_ratio=args.min_lr_ratio,
    )

    # Binary cross-entropy loss
    criterion = nn.BCEWithLogitsLoss()

    print(f"\nOptimizer & Scheduler:")
    print(f"  Peak learning rate: {args.lr}")
    print(f"  Min learning rate: {args.lr * args.min_lr_ratio}")
    print(f"  Weight decay: {args.weight_decay}")
    print(f"  Total training steps: {num_training_steps}")
    print(f"  Warmup steps: {num_warmup_steps} ({args.warmup_ratio*100:.0f}%)")
    print(f"  Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"  Mode: {'Full fine-tuning' if args.full_finetune else 'LoRA'}")

    # Training loop
    print("\n" + "=" * 80)
    print("Training (on train schemas only)...")
    print("=" * 80)

    best_accuracy = 0.0
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rate': [],
    }

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 80)

        # Train
        train_loss, train_acc, avg_lr = train_epoch(
            model, train_loader, optimizer, criterion, device, scheduler
        )

        # Validate
        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device
        )

        # Log metrics
        print(f"\nResults:")
        print(f"  Train Loss: {train_loss:.4f} | Accuracy: {train_acc:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Accuracy: {val_acc:.4f}")
        print(f"  Avg LR: {avg_lr:.6f}")

        # Save history
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['learning_rate'].append(avg_lr)

        # Save best model
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': val_acc,
                'val_loss': val_loss,
                'args': vars(args),
                'train_schemas': list(train_schemas),
                'test_schemas': list(test_schemas),
            }, os.path.join(args.output_dir, 'best_model.pt'))
            print(f"  -> Saved best model (accuracy: {best_accuracy:.4f})")

        # Save checkpoint
        if epoch % args.save_every == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_accuracy': val_acc,
                'val_loss': val_loss,
            }, os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pt'))
            print(f"  -> Saved checkpoint at epoch {epoch}")

    # Save final model
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_accuracy': val_acc,
        'val_loss': val_loss,
        'train_schemas': list(train_schemas),
        'test_schemas': list(test_schemas),
    }, os.path.join(args.output_dir, 'final_model.pt'))

    # Save training history
    with open(os.path.join(args.output_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)
    print(f"\nBest validation accuracy: {best_accuracy:.4f}")
    print(f"Models saved to: {args.output_dir}")
    print(f"\nIMPORTANT: Test schemas ({len(test_schemas)}) were NOT used in training.")
    print("Use evaluate_cross_schema.py to evaluate on held-out test schemas.")


if __name__ == '__main__':
    main()
