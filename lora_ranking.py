"""
LoRA (Low-Rank Adaptation) for QueryFormer + Ranking Head.

Implements efficient fine-tuning using LoRA adapters on attention layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """
    LoRA adapter layer for efficient fine-tuning.

    Adds low-rank decomposition: W' = W + BA
    where B: [d, r], A: [r, d], r << d

    Only B and A are trainable during fine-tuning.
    """

    def __init__(self, in_features, out_features, rank=16, alpha=32, dropout=0.1):
        super().__init__()

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # LoRA matrices (initialized following LoRA paper)
        self.lora_A = nn.Parameter(torch.randn(rank, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))

        # Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        """
        Args:
            x: Input tensor [..., in_features]

        Returns:
            output: LoRA adjustment [..., out_features]
        """
        # x @ A^T -> dropout -> @ B^T -> scale
        result = x @ self.lora_A.T
        result = self.dropout(result)
        result = result @ self.lora_B.T
        result = result * self.scaling

        return result


class LinearWithLoRA(nn.Module):
    """
    Linear layer with LoRA adapter.

    output = W @ x + (B @ A) @ x
    """

    def __init__(self, linear, rank=16, alpha=32, dropout=0.1):
        super().__init__()

        # Original linear layer (frozen)
        self.linear = linear
        self.linear.weight.requires_grad = False
        if self.linear.bias is not None:
            self.linear.bias.requires_grad = False

        # LoRA adapter
        self.lora = LoRALayer(
            linear.in_features,
            linear.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )

    def forward(self, x):
        """
        Args:
            x: Input tensor [..., in_features]

        Returns:
            output: [..., out_features]
        """
        # Original linear transformation
        output = self.linear(x)

        # Add LoRA adjustment
        output = output + self.lora(x)

        return output


def apply_lora_to_attention(model, rank=16, alpha=32, dropout=0.1):
    """
    Apply LoRA to Q, K, V projections in all attention layers.

    Args:
        model: QueryFormer model
        rank: LoRA rank
        alpha: LoRA alpha (scaling factor)
        dropout: LoRA dropout

    Returns:
        Number of LoRA layers added
    """
    num_lora_layers = 0

    # Iterate through all transformer layers
    for layer in model.encoder.layers:
        attention = layer.attention

        # Replace Q, K, V projections with LoRA versions
        attention.q_proj = LinearWithLoRA(attention.q_proj, rank, alpha, dropout)
        attention.k_proj = LinearWithLoRA(attention.k_proj, rank, alpha, dropout)
        attention.v_proj = LinearWithLoRA(attention.v_proj, rank, alpha, dropout)

        num_lora_layers += 3  # Q, K, V

    print(f"Applied LoRA to {num_lora_layers} projection layers (Q, K, V in {len(model.encoder.layers)} transformer layers)")

    return num_lora_layers


def freeze_queryformer(model):
    """
    Freeze all QueryFormer parameters except LoRA adapters.

    Args:
        model: QueryFormer model with LoRA adapters
    """
    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze LoRA parameters
    for name, param in model.named_parameters():
        if 'lora' in name:
            param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    print(f"Frozen QueryFormer: {trainable_params:,} trainable / {total_params:,} total ({100 * trainable_params / total_params:.2f}%)")


def get_trainable_params(model):
    """
    Get all trainable parameters (for optimizer).

    Args:
        model: Model with LoRA adapters

    Returns:
        List of trainable parameters
    """
    return [p for p in model.parameters() if p.requires_grad]


class RankingHead(nn.Module):
    """
    Pairwise ranking head for comparing two plans.

    Takes two plan representations and outputs binary prediction:
    P(plan1 is better than plan2)
    """

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()

        # Compare two plans
        # Input: [plan1_repr, plan2_repr, |plan1 - plan2|, plan1 * plan2]
        self.compare_layer = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, plan1_repr, plan2_repr):
        """
        Args:
            plan1_repr: [batch_size, hidden_dim]
            plan2_repr: [batch_size, hidden_dim]

        Returns:
            logits: [batch_size, 1] - logit for P(plan1 is better)
        """
        # Combine representations (inspired by ESIM/InferSent)
        diff = torch.abs(plan1_repr - plan2_repr)
        prod = plan1_repr * plan2_repr

        combined = torch.cat([plan1_repr, plan2_repr, diff, prod], dim=-1)

        logits = self.compare_layer(combined)

        return logits


class QueryFormerRanking(nn.Module):
    """
    Complete model for pairwise ranking with LoRA.

    Architecture:
    1. QueryFormer encoder (with LoRA adapters)
    2. Ranking head for pairwise comparison
    """

    def __init__(
        self,
        queryformer_encoder,
        hidden_dim=128,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.1,
        head_dropout=0.1,
        freeze_encoder=True,
    ):
        """
        Args:
            queryformer_encoder: Pre-trained QueryFormer encoder
            hidden_dim: Hidden dimension
            lora_rank: LoRA rank
            lora_alpha: LoRA alpha
            lora_dropout: LoRA dropout
            head_dropout: Ranking head dropout
            freeze_encoder: If True, freeze encoder and use LoRA. If False, fine-tune full encoder.
        """
        super().__init__()

        # Store encoder (will add LoRA later)
        self.encoder = queryformer_encoder

        # Ranking head
        self.ranking_head = RankingHead(hidden_dim, head_dropout)

        if freeze_encoder:
            # Apply LoRA to encoder
            apply_lora_to_attention(self, lora_rank, lora_alpha, lora_dropout)

            # Freeze encoder (keep LoRA trainable)
            freeze_queryformer(self)
        else:
            # Full fine-tuning - all encoder parameters are trainable
            print("Full fine-tuning mode: encoder is NOT frozen")
            for param in self.encoder.parameters():
                param.requires_grad = True

        # Make ranking head trainable
        for param in self.ranking_head.parameters():
            param.requires_grad = True

    def forward(self, plan1_inputs, plan2_inputs):
        """
        Args:
            plan1_inputs: Dict with {x, attn_bias, rel_pos, heights}
            plan2_inputs: Dict with {x, attn_bias, rel_pos, heights}

        Returns:
            logits: [batch_size, 1] - logit for P(plan1 is better)
        """
        # Encode both plans
        plan1_repr, _ = self.encoder(
            plan1_inputs['x'],
            plan1_inputs['attn_bias'],
            plan1_inputs['rel_pos'],
            plan1_inputs['heights'],
        )

        plan2_repr, _ = self.encoder(
            plan2_inputs['x'],
            plan2_inputs['attn_bias'],
            plan2_inputs['rel_pos'],
            plan2_inputs['heights'],
        )

        # Compare plans
        logits = self.ranking_head(plan1_repr, plan2_repr)

        return logits

    def predict(self, plan1_inputs, plan2_inputs):
        """
        Predict which plan is better.

        Args:
            plan1_inputs: Dict with {x, attn_bias, rel_pos, heights}
            plan2_inputs: Dict with {x, attn_bias, rel_pos, heights}

        Returns:
            probs: [batch_size] - P(plan1 is better)
        """
        logits = self.forward(plan1_inputs, plan2_inputs)
        probs = torch.sigmoid(logits).squeeze(-1)
        return probs


def load_pretrained_encoder(checkpoint_path, num_node_types, hidden_dim=128):
    """
    Load pre-trained QueryFormer encoder from checkpoint.

    Args:
        checkpoint_path: Path to pre-trained model checkpoint
        num_node_types: Number of node types in vocabulary
        hidden_dim: Hidden dimension

    Returns:
        encoder: Pre-trained QueryFormer encoder
    """
    from .model import QueryFormerCostModel

    # Create model with same architecture
    model = QueryFormerCostModel(
        num_node_types=num_node_types,
        hidden_dim=hidden_dim,
    )

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    # Load state dict (handle different checkpoint formats)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    print(f"Loaded pre-trained encoder from {checkpoint_path}")

    # Return just the encoder
    return model.encoder


def create_ranking_model_from_pretrained(
    checkpoint_path,
    num_node_types,
    hidden_dim=128,
    lora_rank=16,
    lora_alpha=32,
    freeze_encoder=True,
):
    """
    Create ranking model from pre-trained cost prediction model.

    Args:
        checkpoint_path: Path to pre-trained model
        num_node_types: Number of node types
        hidden_dim: Hidden dimension
        lora_rank: LoRA rank
        lora_alpha: LoRA alpha
        freeze_encoder: If True, use LoRA. If False, full fine-tuning.

    Returns:
        ranking_model: QueryFormerRanking with pre-trained encoder
    """
    # Load pre-trained encoder
    encoder = load_pretrained_encoder(checkpoint_path, num_node_types, hidden_dim)

    # Create ranking model
    ranking_model = QueryFormerRanking(
        queryformer_encoder=encoder,
        hidden_dim=hidden_dim,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        freeze_encoder=freeze_encoder,
    )

    # Print parameter statistics
    trainable_params = sum(p.numel() for p in ranking_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in ranking_model.parameters())

    print(f"\nRanking model created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Trainable ratio: {100 * trainable_params / total_params:.2f}%")

    return ranking_model


if __name__ == '__main__':
    # Test LoRA and ranking
    print("Testing LoRA + Ranking...")

    from .model import QueryFormer

    # Create base encoder
    num_node_types = 50
    hidden_dim = 128
    batch_size = 4
    max_nodes = 30

    encoder = QueryFormer(
        num_node_types=num_node_types,
        hidden_dim=hidden_dim,
    )

    print(f"Base encoder: {sum(p.numel() for p in encoder.parameters())} parameters")

    # Create ranking model with LoRA
    ranking_model = QueryFormerRanking(
        queryformer_encoder=encoder,
        hidden_dim=hidden_dim,
        lora_rank=16,
        lora_alpha=32,
    )

    trainable_params = sum(p.numel() for p in ranking_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in ranking_model.parameters())

    print(f"\nWith LoRA + Ranking Head:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    # Test forward pass
    plan1_inputs = {
        'x': torch.randn(batch_size, max_nodes, 5),
        'attn_bias': torch.ones(batch_size, max_nodes, max_nodes),
        'rel_pos': torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes)),
        'heights': torch.randint(0, 10, (batch_size, max_nodes)),
    }

    plan2_inputs = {
        'x': torch.randn(batch_size, max_nodes, 5),
        'attn_bias': torch.ones(batch_size, max_nodes, max_nodes),
        'rel_pos': torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes)),
        'heights': torch.randint(0, 10, (batch_size, max_nodes)),
    }

    with torch.no_grad():
        logits = ranking_model(plan1_inputs, plan2_inputs)
        probs = ranking_model.predict(plan1_inputs, plan2_inputs)

    print(f"\nForward pass:")
    print(f"  Logits shape: {logits.shape}")
    print(f"  Probs shape: {probs.shape}")
    print(f"  Probs: {probs}")

    print("\nLoRA test passed!")
