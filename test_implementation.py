"""
Quick test script to verify QueryFormer implementation.

Run this to check that all components are working correctly.
"""
import torch
import numpy as np
from pathlib import Path


def test_utils():
    """Test utility functions."""
    print("Testing utils...")
    from .utils import floyd_warshall_rewrite, Normalizer, q_error, set_seed

    # Test Floyd-Warshall
    adj = np.array([
        [False, True, False],
        [False, False, True],
        [False, False, False],
    ])
    dist = floyd_warshall_rewrite(adj)
    assert dist[0, 2] == 2, "Floyd-Warshall failed"

    # Test Normalizer
    normalizer = Normalizer(log_scale=True)
    labels = np.array([1.0, 10.0, 100.0])
    norm = normalizer.normalize_labels(labels)
    unnorm = normalizer.unnormalize_labels(norm)
    assert np.allclose(labels, unnorm, rtol=0.01), "Normalizer failed"

    # Test Q-error
    preds = [10.0, 20.0, 30.0]
    actuals = [5.0, 25.0, 30.0]
    metrics = q_error(preds, actuals)
    assert 'q_median' in metrics, "Q-error failed"

    # Test set_seed
    set_seed(42)
    r1 = torch.rand(1).item()
    set_seed(42)
    r2 = torch.rand(1).item()
    assert r1 == r2, "set_seed failed"

    print("  ✓ All utils tests passed")


def test_model():
    """Test model components."""
    print("Testing model...")
    from .model import FeatureEmbed, TreeAttention, TransformerLayer, QueryFormer, QueryFormerCostModel

    batch_size = 2
    max_nodes = 10
    hidden_dim = 32
    num_node_types = 20

    # Test FeatureEmbed
    feature_embed = FeatureEmbed(num_node_types, hidden_dim)
    # Create proper input: node_type, depth, numeric features (rows, cost, width)
    x = torch.zeros(batch_size, max_nodes, 5)
    x[:, :, 0] = torch.randint(0, num_node_types, (batch_size, max_nodes)).float()  # node types
    x[:, :, 1] = torch.randint(0, 10, (batch_size, max_nodes)).float()  # depths
    x[:, :, 2:5] = torch.randn(batch_size, max_nodes, 3)  # numeric features
    emb = feature_embed(x)
    assert emb.shape == (batch_size, max_nodes, hidden_dim), "FeatureEmbed failed"

    # Test TreeAttention
    attention = TreeAttention(hidden_dim, num_heads=4)
    attn_bias = torch.ones(batch_size, max_nodes, max_nodes)
    rel_pos = torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes))
    out = attention(emb, attn_bias, rel_pos)
    assert out.shape == (batch_size, max_nodes, hidden_dim), "TreeAttention failed"

    # Test TransformerLayer
    layer = TransformerLayer(hidden_dim, num_heads=4, ffn_dim=128)
    out = layer(emb, attn_bias, rel_pos)
    assert out.shape == (batch_size, max_nodes, hidden_dim), "TransformerLayer failed"

    # Test QueryFormer
    encoder = QueryFormer(num_node_types, hidden_dim=hidden_dim, num_layers=2, num_heads=4)
    heights = torch.randint(0, 5, (batch_size, max_nodes))
    plan_repr, node_repr = encoder(x, attn_bias, rel_pos, heights)
    assert plan_repr.shape == (batch_size, hidden_dim), "QueryFormer plan_repr failed"
    assert node_repr.shape == (batch_size, max_nodes, hidden_dim), "QueryFormer node_repr failed"

    # Test QueryFormerCostModel
    cost_model = QueryFormerCostModel(num_node_types, hidden_dim=hidden_dim, num_layers=2, num_heads=4)
    cost_pred = cost_model(x, attn_bias, rel_pos, heights)
    assert cost_pred.shape == (batch_size, 1), "QueryFormerCostModel failed"

    print("  ✓ All model tests passed")


def test_lora():
    """Test LoRA components."""
    print("Testing LoRA...")
    from .model import QueryFormer
    from .lora_ranking import (
        LoRALayer, LinearWithLoRA, apply_lora_to_attention,
        freeze_queryformer, get_trainable_params,
        RankingHead, QueryFormerRanking
    )

    hidden_dim = 32
    num_node_types = 20
    batch_size = 2

    # Test LoRALayer
    lora = LoRALayer(hidden_dim, hidden_dim, rank=8)
    x = torch.randn(batch_size, hidden_dim)
    out = lora(x)
    assert out.shape == (batch_size, hidden_dim), "LoRALayer failed"

    # Test LinearWithLoRA
    linear = torch.nn.Linear(hidden_dim, hidden_dim)
    linear_lora = LinearWithLoRA(linear, rank=8)
    out = linear_lora(x)
    assert out.shape == (batch_size, hidden_dim), "LinearWithLoRA failed"

    # Test RankingHead
    ranking_head = RankingHead(hidden_dim)
    plan1_repr = torch.randn(batch_size, hidden_dim)
    plan2_repr = torch.randn(batch_size, hidden_dim)
    logits = ranking_head(plan1_repr, plan2_repr)
    assert logits.shape == (batch_size, 1), "RankingHead failed"

    # Test QueryFormerRanking
    encoder = QueryFormer(num_node_types, hidden_dim=hidden_dim, num_layers=2, num_heads=4)
    ranking_model = QueryFormerRanking(encoder, hidden_dim=hidden_dim, lora_rank=8)

    # Check that LoRA was applied and parameters frozen
    trainable_params = get_trainable_params(ranking_model)
    total_params = list(ranking_model.parameters())
    assert len(trainable_params) < len(total_params), "Freezing failed"

    # Test forward pass
    max_nodes = 10
    # Create proper input tensors
    x1 = torch.zeros(batch_size, max_nodes, 5)
    x1[:, :, 0] = torch.randint(0, num_node_types, (batch_size, max_nodes)).float()  # node types
    x1[:, :, 1] = torch.randint(0, 10, (batch_size, max_nodes)).float()  # depths
    x1[:, :, 2:5] = torch.randn(batch_size, max_nodes, 3)  # numeric features

    x2 = torch.zeros(batch_size, max_nodes, 5)
    x2[:, :, 0] = torch.randint(0, num_node_types, (batch_size, max_nodes)).float()  # node types
    x2[:, :, 1] = torch.randint(0, 10, (batch_size, max_nodes)).float()  # depths
    x2[:, :, 2:5] = torch.randn(batch_size, max_nodes, 3)  # numeric features

    plan1_inputs = {
        'x': x1,
        'attn_bias': torch.ones(batch_size, max_nodes, max_nodes),
        'rel_pos': torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes)),
        'heights': torch.randint(0, 5, (batch_size, max_nodes)),
    }
    plan2_inputs = {
        'x': x2,
        'attn_bias': torch.ones(batch_size, max_nodes, max_nodes),
        'rel_pos': torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes)),
        'heights': torch.randint(0, 5, (batch_size, max_nodes)),
    }

    logits = ranking_model(plan1_inputs, plan2_inputs)
    assert logits.shape == (batch_size, 1), "QueryFormerRanking forward failed"

    probs = ranking_model.predict(plan1_inputs, plan2_inputs)
    assert probs.shape == (batch_size,), "QueryFormerRanking predict failed"
    assert torch.all((probs >= 0) & (probs <= 1)), "QueryFormerRanking probs out of range"

    print("  ✓ All LoRA tests passed")


def test_dataset():
    """Test dataset (requires data file)."""
    print("Testing dataset...")

    # Check if data file exists
    data_file = Path('data/spider_plan_variants.json')
    if not data_file.exists():
        print("  ⚠ Skipping dataset test (data file not found)")
        print(f"    Expected: {data_file.absolute()}")
        return

    from .dataset import SpiderPlanDataset

    # Load small subset
    dataset = SpiderPlanDataset(str(data_file), max_nodes=30, normalize=True)

    assert len(dataset) > 0, "Dataset is empty"
    assert dataset.num_node_types > 0, "No node types found"

    # Get a sample
    sample = dataset[0]

    assert 'x' in sample, "Missing 'x' in sample"
    assert 'attn_bias' in sample, "Missing 'attn_bias' in sample"
    assert 'rel_pos' in sample, "Missing 'rel_pos' in sample"
    assert 'heights' in sample, "Missing 'heights' in sample"
    assert 'label' in sample, "Missing 'label' in sample"

    assert sample['x'].shape[0] == 30, "Wrong max_nodes in x"
    assert sample['x'].shape[1] == 5, "Wrong feature dim in x"
    assert sample['attn_bias'].shape == (30, 30), "Wrong attn_bias shape"
    assert sample['rel_pos'].shape == (30, 30), "Wrong rel_pos shape"
    assert sample['heights'].shape == (30,), "Wrong heights shape"

    print(f"  ✓ Dataset test passed ({len(dataset)} samples, {dataset.num_node_types} node types)")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("Running QueryFormer Implementation Tests")
    print("=" * 80 + "\n")

    try:
        test_utils()
        test_model()
        test_lora()
        test_dataset()

        print("\n" + "=" * 80)
        print("✓ All tests passed! Implementation is working correctly.")
        print("=" * 80 + "\n")

        print("Next steps:")
        print("  1. Run pre-training: python -m cross_plan_ranker.train_cost_prediction")
        print("  2. Create ranking tensors: python -m cross_plan_ranker.dataset --mode create_ranking")
        print("  3. Run fine-tuning: python -m cross_plan_ranker.train_ranking")
        print("\nSee USAGE.md for detailed instructions.")

    except Exception as e:
        print("\n" + "=" * 80)
        print("✗ Test failed!")
        print("=" * 80)
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    import sys
    sys.exit(run_all_tests())
