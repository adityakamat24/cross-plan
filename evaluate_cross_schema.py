"""
Cross-schema evaluation script for QueryFormer ranking.

Evaluates models on held-out test schemas that were NOT seen during training.
Computes multiple baselines for comparison.
"""
import os
import argparse
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SpiderRankingDataset
from .dataset_cross_schema import SpiderPlanDatasetCrossSchema, load_schema_split
from .model import QueryFormerCostModel
from .lora_ranking import QueryFormerRanking, load_pretrained_encoder
from .utils import pad_1d_unsqueeze, pad_2d_unsqueeze, pad_attn_bias_unsqueeze, pad_rel_pos_unsqueeze


def evaluate_pretrained_model_on_ranking(pretrained_checkpoint, data_file, test_schemas, max_nodes=30):
    """
    Evaluate pre-trained cost model on ranking task.
    Uses predicted cost to rank plans (lower = better).
    """
    print("\n" + "=" * 70)
    print("Evaluating PRE-TRAINED model on test schemas...")
    print("=" * 70)

    # Load checkpoint
    checkpoint = torch.load(pretrained_checkpoint, map_location='cpu', weights_only=False)
    num_node_types = checkpoint['vocab']['num_node_types']

    # Create model
    model = QueryFormerCostModel(num_node_types=num_node_types)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded pre-trained model from {pretrained_checkpoint}")

    # Load dataset for feature building (use test schemas)
    dataset = SpiderPlanDatasetCrossSchema(data_file, max_nodes=max_nodes, schema_filter=test_schemas)

    # Load original data for pairwise comparison
    with open(data_file, 'r') as f:
        original_data = json.load(f)

    # Filter to test schemas
    test_questions = [entry for entry in original_data if entry['db_id'] in test_schemas]
    print(f"Test questions: {len(test_questions)} (from {len(test_schemas)} test schemas)")

    # Evaluate
    correct = 0
    total = 0
    cost_heuristic_correct = 0

    for entry in tqdm(test_questions, desc="Evaluating"):
        variants = entry['variants']

        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                var1 = variants[i]
                var2 = variants[j]

                plan1 = var1['plan']['Plan']
                plan2 = var2['plan']['Plan']

                # Build features
                x1, attn1, rel1, h1 = dataset._build_features(plan1)
                x2, attn2, rel2, h2 = dataset._build_features(plan2)

                # Skip identical pairs
                if torch.equal(x1, x2):
                    continue

                # Pad
                x1 = pad_2d_unsqueeze(x1, max_nodes)
                attn1 = pad_attn_bias_unsqueeze(attn1, max_nodes)
                rel1 = pad_rel_pos_unsqueeze(rel1, max_nodes)
                h1 = pad_1d_unsqueeze(h1, max_nodes)

                x2 = pad_2d_unsqueeze(x2, max_nodes)
                attn2 = pad_attn_bias_unsqueeze(attn2, max_nodes)
                rel2 = pad_rel_pos_unsqueeze(rel2, max_nodes)
                h2 = pad_1d_unsqueeze(h2, max_nodes)

                # Get cost predictions
                with torch.no_grad():
                    cost_pred1 = model(x1, attn1, rel1, h1).item()
                    cost_pred2 = model(x2, attn2, rel2, h2).item()

                # Ground truth
                label = 1.0 if var1['latency_ms'] < var2['latency_ms'] else 0.0

                # Pre-trained model: lower predicted cost = better
                pred = 1.0 if cost_pred1 < cost_pred2 else 0.0

                if pred == label:
                    correct += 1

                # Cost heuristic baseline
                optimizer_cost1 = plan1.get('Total Cost', 0)
                optimizer_cost2 = plan2.get('Total Cost', 0)
                cost_pred_heuristic = 1.0 if optimizer_cost1 < optimizer_cost2 else 0.0
                if cost_pred_heuristic == label:
                    cost_heuristic_correct += 1

                total += 1

    pretrain_acc = correct / total * 100
    heuristic_acc = cost_heuristic_correct / total * 100

    return {
        'pretrain_accuracy': pretrain_acc,
        'heuristic_accuracy': heuristic_acc,
        'total_pairs': total,
    }


def evaluate_finetuned_model(finetuned_checkpoint, test_tensor_file, num_node_types=20, hidden_dim=128):
    """
    Evaluate fine-tuned ranking model on test data.
    Supports both LoRA and full fine-tuning checkpoints.
    """
    print("\n" + "=" * 70)
    print("Evaluating FINE-TUNED model on test schemas...")
    print("=" * 70)

    # Load checkpoint
    checkpoint = torch.load(finetuned_checkpoint, map_location='cpu', weights_only=False)

    # Get args from checkpoint if available
    if 'args' in checkpoint:
        args = checkpoint['args']
        hidden_dim = args.get('hidden_dim', hidden_dim)
        # Check if this was trained with LoRA or full fine-tuning
        use_lora = not args.get('full_finetune', False)
        lora_rank = args.get('lora_rank', 16)
        lora_alpha = args.get('lora_alpha', 32)
    else:
        # Try to detect from state dict keys
        state_dict_keys = list(checkpoint['model_state_dict'].keys())
        use_lora = any('lora' in k for k in state_dict_keys)
        lora_rank = 16
        lora_alpha = 32

    if use_lora:
        print(f"LoRA mode detected: rank={lora_rank}, alpha={lora_alpha}")
        # Use create_ranking_model_from_pretrained which handles LoRA
        from .lora_ranking import create_ranking_model_from_pretrained

        # We need to find the pretrained model path from args
        pretrained_path = args.get('pretrained_model', 'models/queryformer_pretrained_cross_schema_v1/best_model.pt') if 'args' in checkpoint else 'models/queryformer_pretrained_cross_schema_v1/best_model.pt'

        model = create_ranking_model_from_pretrained(
            checkpoint_path=pretrained_path,
            num_node_types=num_node_types,
            hidden_dim=hidden_dim,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            freeze_encoder=True,  # LoRA mode
        )
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Full fine-tuning mode: encoder is NOT frozen")
        # Create model without LoRA
        from .model import QueryFormer

        encoder = QueryFormer(
            num_node_types=num_node_types,
            hidden_dim=hidden_dim,
        )

        model = QueryFormerRanking(
            queryformer_encoder=encoder,
            hidden_dim=hidden_dim,
            freeze_encoder=False,
        )
        model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()
    print(f"Loaded fine-tuned model from {finetuned_checkpoint}")

    # Load test dataset
    dataset = SpiderRankingDataset(test_tensor_file)
    print(f"Loaded {len(dataset)} test pairs")

    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    # Evaluate
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            plan1_inputs = {
                'x': batch['plan1']['x'],
                'attn_bias': batch['plan1']['attn_bias'],
                'rel_pos': batch['plan1']['rel_pos'],
                'heights': batch['plan1']['heights'],
            }

            plan2_inputs = {
                'x': batch['plan2']['x'],
                'attn_bias': batch['plan2']['attn_bias'],
                'rel_pos': batch['plan2']['rel_pos'],
                'heights': batch['plan2']['heights'],
            }

            labels = batch['label']

            # Forward pass
            logits = model(plan1_inputs, plan2_inputs).squeeze(-1)
            preds = (torch.sigmoid(logits) > 0.5).float()

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100

    return {
        'finetuned_accuracy': accuracy,
        'total_pairs': total,
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate models on cross-schema test data')

    # Data
    parser.add_argument('--data_file', type=str, default='data/spider_plan_variants.json',
                        help='Path to spider_plan_variants.json')
    parser.add_argument('--split_file', type=str, default='data/cross_schema_split.json',
                        help='Path to cross_schema_split.json')
    parser.add_argument('--test_tensor_file', type=str,
                        default='data/processed_tensors/spider_ranking_tensors_cross_schema_test.pt',
                        help='Path to test ranking tensors')
    parser.add_argument('--max_nodes', type=int, default=30,
                        help='Maximum nodes in plan tree')

    # Models
    parser.add_argument('--pretrained_model', type=str,
                        default='models/queryformer_pretrained_cross_schema_v1/best_model.pt',
                        help='Path to pre-trained model checkpoint')
    parser.add_argument('--finetuned_model', type=str,
                        default='models/queryformer_ranking_cross_schema_v1/best_model.pt',
                        help='Path to fine-tuned ranking model checkpoint')

    # Output
    parser.add_argument('--output_file', type=str, default='results/cross_schema_evaluation.json',
                        help='Output file for results')

    args = parser.parse_args()

    # Load schema split
    train_schemas, test_schemas = load_schema_split(args.split_file)
    print(f"Train schemas: {len(train_schemas)}")
    print(f"Test schemas: {len(test_schemas)}")

    results = {
        'train_schemas': len(train_schemas),
        'test_schemas': len(test_schemas),
        'random_baseline': 50.0,
    }

    # Evaluate pre-trained model
    if os.path.exists(args.pretrained_model):
        pretrain_results = evaluate_pretrained_model_on_ranking(
            args.pretrained_model,
            args.data_file,
            test_schemas,
            args.max_nodes,
        )
        results.update(pretrain_results)
        print(f"\nPre-trained model accuracy: {pretrain_results['pretrain_accuracy']:.2f}%")
        print(f"Cost heuristic accuracy: {pretrain_results['heuristic_accuracy']:.2f}%")
    else:
        print(f"\nWarning: Pre-trained model not found at {args.pretrained_model}")

    # Evaluate fine-tuned model
    if os.path.exists(args.finetuned_model) and os.path.exists(args.test_tensor_file):
        # Get num_node_types from pretrained checkpoint
        if os.path.exists(args.pretrained_model):
            checkpoint = torch.load(args.pretrained_model, map_location='cpu', weights_only=False)
            num_node_types = checkpoint['vocab']['num_node_types']
        else:
            num_node_types = 20

        finetuned_results = evaluate_finetuned_model(
            args.finetuned_model,
            args.test_tensor_file,
            num_node_types=num_node_types,
        )
        results.update(finetuned_results)
        print(f"\nFine-tuned model accuracy: {finetuned_results['finetuned_accuracy']:.2f}%")
    else:
        print(f"\nWarning: Fine-tuned model or test tensors not found")

    # Print summary
    print("\n" + "=" * 70)
    print("CROSS-SCHEMA EVALUATION RESULTS")
    print("=" * 70)
    print(f"Test schemas: {len(test_schemas)} (NOT seen during training)")
    print(f"Total test pairs: {results.get('total_pairs', 'N/A')}")
    print()
    print(f"  Random baseline:           50.00%")
    print(f"  Cost heuristic:            {results.get('heuristic_accuracy', 'N/A'):.2f}%" if 'heuristic_accuracy' in results else "  Cost heuristic:            N/A")
    print(f"  Pre-trained model:         {results.get('pretrain_accuracy', 'N/A'):.2f}%" if 'pretrain_accuracy' in results else "  Pre-trained model:         N/A")
    print(f"  Fine-tuned model:          {results.get('finetuned_accuracy', 'N/A'):.2f}%" if 'finetuned_accuracy' in results else "  Fine-tuned model:          N/A")

    if 'pretrain_accuracy' in results and 'finetuned_accuracy' in results:
        improvement = results['finetuned_accuracy'] - results['pretrain_accuracy']
        print(f"\n  Improvement from fine-tuning: +{improvement:.2f}%")

    # Save results
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_file}")


if __name__ == '__main__':
    main()
