# Cross-Plan: Query Plan Ranking with Tree Transformers

A PyTorch implementation of a tree-aware transformer model for query execution plan ranking with LoRA transfer learning.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Features

- **Tree-Aware Transformer**: Custom attention mechanism that understands hierarchical query plan structure
- **Two-Phase Training**: Pre-training on cost prediction + fine-tuning on pairwise ranking
- **LoRA Integration**: Efficient fine-tuning using Low-Rank Adaptation (only 1-2% trainable parameters)
- **Cross-Schema Evaluation**: Proper generalization testing on unseen database schemas
- **Spider Dataset**: 35,274 query plan variants across 134 database schemas

## Table of Contents

- [Architecture](#architecture)
- [Installation](#installation)
- [Dataset Setup](#dataset-setup)
- [Quick Start](#quick-start)
- [Training](#training)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Results](#results)
- [Citation](#citation)

## Architecture

### Phase 1: Pre-training (Cost Prediction)
```
Query Plan Tree → Cross-Plan Encoder → Cost Prediction Head → Execution Time
```

- **Model**: Tree transformer with 8 layers, 8 attention heads
- **Task**: Regression on log-normalized execution times
- **Loss**: Mean Squared Error (MSE)
- **Metric**: Q-error (standard for cost estimation)

### Phase 2: Fine-tuning (Pairwise Ranking)
```
Plan A ─┐
        ├─→ Cross-Plan Encoder (LoRA) → Ranking Head → P(A is faster than B)
Plan B ─┘
```

- **Model**: Pre-trained encoder + LoRA adapters + ranking head
- **Task**: Binary classification (which plan executes faster)
- **Loss**: Binary Cross-Entropy
- **Metric**: Ranking accuracy

### Model Architecture Details

```python
Cross-Plan Transformer:
├── Feature Embedding (dim: 128)
│   ├── Node type embedding (categorical)
│   ├── Depth embedding (categorical)
│   └── Numeric features (rows, cost, width)
├── Super Token (CLS-like for plan representation)
├── Height Encoding (tree structure)
├── 8 × Transformer Layers
│   ├── Tree-Aware Multi-Head Attention (8 heads)
│   │   ├── Q, K, V projections (with LoRA in Phase 2)
│   │   ├── Relative position bias (shortest path)
│   │   └── Attention masking (tree structure)
│   └── Feed-Forward Network (dim: 512)
└── Output: Plan representation (dim: 128)
```

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.0+ (optional, for GPU acceleration)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/cross-plan.git
cd cross-plan
```

2. **Create a virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy tqdm
```

4. **Install the package**
```bash
pip install -e .
```

## Dataset Setup

### Spider Dataset Structure

The project expects data in the following format:

```
data/
├── spider_plan_variants.json          # Raw plan variants with execution times
├── cross_schema_split.json            # Train/test schema split
└── processed_tensors/                 # (Generated during training)
    └── spider_ranking_tensors.pt
```

### Data Format

**spider_plan_variants.json**:
```json
[
  {
    "db_id": "concert_singer",
    "question": "How many singers are there?",
    "variants": [
      {
        "plan_tree": {
          "node_type": "Aggregate",
          "children": [{"node_type": "SeqScan", "table": "singer"}],
          "rows": 10,
          "cost": 1.5,
          "width": 4
        },
        "execution_time_ms": 2.5
      }
    ]
  }
]
```

**cross_schema_split.json**:
```json
{
  "train_schemas": ["concert_singer", "museum_visit", ...],
  "test_schemas": ["world_1", "flight_2", ...]
}
```

### Generate Your Own Data

If you have PostgreSQL query plans and execution times:

```python
import json

# Convert your data to the expected format
data = []
for query in your_queries:
    entry = {
        "db_id": query.database,
        "question": query.sql,
        "variants": []
    }

    for plan in query.plan_variants:
        variant = {
            "plan_tree": plan.tree,  # Nested dict with node_type, children, rows, cost, width
            "execution_time_ms": plan.execution_time
        }
        entry["variants"].append(variant)

    data.append(entry)

with open("data/spider_plan_variants.json", "w") as f:
    json.dump(data, f, indent=2)
```

## Quick Start

### 1. Pre-training on Cost Prediction (3 hours on GPU)

```bash
python -m cross_plan_ranker.train_cost_prediction \
  --data_file data/spider_plan_variants.json \
  --output_dir models/cross_plan_pretrained \
  --epochs 30 \
  --batch_size 64 \
  --lr 0.001 \
  --seed 42
```

**Output**: `models/cross_plan_pretrained/best_model.pt`

### 2. Fine-tuning on Pairwise Ranking (1-2 hours on GPU)

```bash
python -m cross_plan_ranker.train_ranking \
  --pretrained_model models/cross_plan_pretrained/best_model.pt \
  --data_file data/spider_plan_variants.json \
  --output_dir models/cross_plan_ranking_lora \
  --epochs 20 \
  --batch_size 32 \
  --lr 0.0001 \
  --lora_rank 16 \
  --lora_alpha 32
```

**Output**: `models/cross_plan_ranking_lora/best_model.pt`

### 3. Evaluate on Test Set

```bash
python -m cross_plan_ranker.evaluate_cross_schema \
  --pretrained_model models/cross_plan_pretrained_cross_schema_v1/best_model.pt \
  --finetuned_model models/cross_plan_ranking_cross_schema_v1/best_model.pt \
  --data_file data/spider_plan_variants.json \
  --split_file data/cross_schema_split.json
```

## Training

### Pre-training (Phase 1): Cost Prediction

#### Standard Split (Random 90/10)

```bash
python -m cross_plan_ranker.train_cost_prediction \
  --data_file data/spider_plan_variants.json \
  --output_dir models/cross_plan_pretrained \
  --epochs 30 \
  --batch_size 64 \
  --lr 0.001 \
  --weight_decay 1e-5 \
  --val_split 0.1 \
  --save_every 5 \
  --seed 42
```

#### Cross-Schema Split (Train on some schemas, test on others)

```bash
python -m cross_plan_ranker.train_cost_prediction_cross_schema \
  --data_file data/spider_plan_variants.json \
  --split_file data/cross_schema_split.json \
  --output_dir models/cross_plan_pretrained_cross_schema_v1 \
  --epochs 30 \
  --batch_size 64 \
  --lr 0.001 \
  --seed 42
```

**Expected Results**:
- **Q-error (median)**: 2-3x
- **Q-error (90th percentile)**: 10-20x
- **Training time**: ~2-3 hours on RTX 3060

### Fine-tuning (Phase 2): Pairwise Ranking

#### With LoRA (Recommended - Fast & Memory Efficient)

```bash
python -m cross_plan_ranker.train_ranking \
  --pretrained_model models/cross_plan_pretrained/best_model.pt \
  --data_file data/spider_plan_variants.json \
  --output_dir models/cross_plan_ranking_lora \
  --epochs 20 \
  --batch_size 32 \
  --lr 0.0001 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --lora_dropout 0.1 \
  --seed 42
```

#### Cross-Schema with Learning Rate Scheduling

```bash
python -m cross_plan_ranker.train_ranking_cross_schema_v2 \
  --pretrained_model models/cross_plan_pretrained_cross_schema_v1/best_model.pt \
  --data_file data/spider_plan_variants.json \
  --split_file data/cross_schema_split.json \
  --output_dir models/cross_plan_ranking_cross_schema_v2 \
  --epochs 20 \
  --batch_size 32 \
  --lr 0.0001 \
  --warmup_epochs 2 \
  --lora_rank 16 \
  --seed 42
```

**Expected Results**:
- **Ranking accuracy**: 70-80%+
- **Trainable parameters**: ~1-2% of total (thanks to LoRA)
- **Training time**: ~1-2 hours on RTX 3060

### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_file` | Required | Path to spider_plan_variants.json |
| `--output_dir` | Required | Where to save checkpoints |
| `--epochs` | 30 | Number of training epochs |
| `--batch_size` | 64/32 | Batch size (64 for pre-train, 32 for ranking) |
| `--lr` | 0.001 | Learning rate |
| `--lora_rank` | 16 | LoRA rank (lower = fewer parameters) |
| `--lora_alpha` | 32 | LoRA scaling factor |
| `--seed` | 42 | Random seed for reproducibility |
| `--val_split` | 0.1 | Validation split ratio |

## Evaluation

### Cross-Schema Evaluation

Tests model on database schemas NOT seen during training:

```bash
python -m cross_plan_ranker.evaluate_cross_schema \
  --pretrained_model models/cross_plan_pretrained_cross_schema_v1/best_model.pt \
  --finetuned_model models/cross_plan_ranking_cross_schema_v1/best_model.pt \
  --data_file data/spider_plan_variants.json \
  --split_file data/cross_schema_split.json \
  --output_file results/cross_schema_evaluation.json
```

This will evaluate:
1. **Random baseline** (50% accuracy)
2. **Pre-trained model** (using predicted cost for ranking)
3. **Fine-tuned ranking model** (with LoRA)

**Output** (`results/cross_schema_evaluation.json`):
```json
{
  "random_baseline": {
    "accuracy": 0.500,
    "avg_rank_error": 2.5
  },
  "pretrained_model": {
    "accuracy": 0.625,
    "avg_rank_error": 1.8
  },
  "finetuned_model": {
    "accuracy": 0.742,
    "avg_rank_error": 1.2
  }
}
```

### Testing Your Model

```python
import torch
from cross_plan_ranker import QueryFormerCostModel, QueryFormerRanking

# Load pre-trained model for cost prediction
checkpoint = torch.load('models/cross_plan_pretrained/best_model.pt')
cost_model = QueryFormerCostModel(num_node_types=50)
cost_model.load_state_dict(checkpoint['model_state_dict'])
cost_model.eval()

# Predict cost for a plan
with torch.no_grad():
    cost = cost_model(plan_features['x'],
                      plan_features['attn_bias'],
                      plan_features['rel_pos'],
                      plan_features['heights'])
    print(f"Predicted execution time: {cost.item():.2f}ms")

# Load ranking model
from cross_plan_ranker import load_pretrained_encoder, create_ranking_model_from_pretrained

ranking_model = create_ranking_model_from_pretrained(
    checkpoint_path='models/cross_plan_pretrained/best_model.pt',
    num_node_types=50
)
ranking_model.eval()

# Compare two plans
with torch.no_grad():
    prob = ranking_model.predict(plan_a, plan_b)
    print(f"Probability Plan A is faster: {prob.item():.2%}")
```

## Project Structure

```
cross-plan/
├── README.md                           # This file
├── cross_plan_ranker/                  # Main package
│   ├── __init__.py                     # Package exports
│   ├── model.py                        # Cross-Plan transformer architecture
│   ├── lora_ranking.py                 # LoRA + ranking head
│   ├── dataset.py                      # Spider dataset adapter
│   ├── dataset_cross_schema.py         # Cross-schema split support
│   ├── utils.py                        # Utility functions
│   ├── train_cost_prediction.py        # Pre-training script
│   ├── train_cost_prediction_cross_schema.py
│   ├── train_ranking.py                # Fine-tuning script (LoRA)
│   ├── train_ranking_cross_schema.py
│   ├── train_ranking_cross_schema_v2.py  # With LR scheduling
│   ├── evaluate_cross_schema.py        # Evaluation script
│   ├── test_implementation.py          # Unit tests
│   ├── README.md                       # Detailed documentation
│   ├── QUICKSTART.md                   # Quick start guide
│   ├── USAGE.md                        # Usage examples
│   └── IMPLEMENTATION_SUMMARY.md       # Implementation details
├── plots/                              # Visualization scripts
│   ├── generate_all_plots.py
│   ├── generate_final_plots.py
│   ├── generate_original_plots.py
│   └── generate_advanced_plots.py
├── data/                               # Dataset directory
│   ├── spider_plan_variants.json       # Plan data (not included)
│   └── cross_schema_split.json         # Train/test split (not included)
├── models/                             # Saved checkpoints (not tracked)
│   ├── cross_plan_pretrained/
│   ├── cross_plan_pretrained_v2/
│   ├── cross_plan_ranking_lora/
│   └── ...
└── results/                            # Evaluation results
    └── cross_schema_evaluation.json
```

## Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size
--batch_size 16  # instead of 32 or 64

# Or use CPU (slower)
export CUDA_VISIBLE_DEVICES=""
```

### Poor Q-error Results
- Ensure you're training for enough epochs (30+)
- Check that your data has diverse execution times
- Verify tree structure is correct (attn_bias, rel_pos)

### Low Ranking Accuracy
- Make sure pre-trained model converged (check Q-error)
- Use a lower learning rate (0.0001 or 0.00005)
- Train for more epochs (20-30)

### Import Errors
```bash
# Install in development mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/cross-plan"
```
