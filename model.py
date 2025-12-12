"""
QueryFormer: Tree Transformer Model for Query Plan Representation.

Based on "Queryformer: A tree transformer model for query plan representation" (VLDB 2022)
by Zhao et al.

Key features:
- Tree-aware attention with shortest path bias
- Height and relative position encoding
- Multi-head attention with 8 heads
- Super token (CLS-like) for plan-level representation
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureEmbed(nn.Module):
    """
    Embeds plan node features into dense vectors.

    Features:
    - Node type (categorical)
    - Depth (categorical)
    - Numeric features: rows, cost, width (continuous)
    """

    def __init__(self, num_node_types, hidden_dim=128, max_depth=20):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Embeddings for categorical features
        self.node_type_embed = nn.Embedding(num_node_types + 1, hidden_dim, padding_idx=0)
        self.depth_embed = nn.Embedding(max_depth + 1, hidden_dim)

        # Projection for numeric features (3: rows, cost, width)
        self.numeric_proj = nn.Linear(3, hidden_dim)

        # Combine embeddings
        self.combine = nn.Linear(hidden_dim * 3, hidden_dim)

        # Layer norm
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        """
        Args:
            x: Node features [batch_size, max_nodes, 5]
               - x[:, :, 0]: node type (int)
               - x[:, :, 1]: depth (int)
               - x[:, :, 2:5]: numeric features (rows, cost, width)

        Returns:
            embeddings: [batch_size, max_nodes, hidden_dim]
        """
        batch_size, max_nodes, _ = x.shape

        # Extract features
        node_types = x[:, :, 0].long()  # [batch_size, max_nodes]
        depths = x[:, :, 1].long()  # [batch_size, max_nodes]
        numeric = x[:, :, 2:5]  # [batch_size, max_nodes, 3]

        # Embed categorical features
        type_emb = self.node_type_embed(node_types)  # [batch_size, max_nodes, hidden_dim]
        depth_emb = self.depth_embed(depths)  # [batch_size, max_nodes, hidden_dim]

        # Project numeric features
        numeric_emb = self.numeric_proj(numeric)  # [batch_size, max_nodes, hidden_dim]

        # Combine all embeddings
        combined = torch.cat([type_emb, depth_emb, numeric_emb], dim=-1)  # [batch_size, max_nodes, hidden_dim * 3]
        embeddings = self.combine(combined)  # [batch_size, max_nodes, hidden_dim]

        # Layer norm
        embeddings = self.layer_norm(embeddings)

        return embeddings


class TreeAttention(nn.Module):
    """
    Multi-head attention with tree-aware bias.

    Uses shortest path distance to bias attention scores.
    """

    def __init__(self, hidden_dim, num_heads, max_rel_pos=30, dropout=0.1):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        # Q, K, V projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # Output projection
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Relative position bias
        self.rel_pos_bias = nn.Embedding(max_rel_pos + 1, num_heads)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_bias, rel_pos):
        """
        Args:
            x: Input features [batch_size, max_nodes, hidden_dim]
            attn_bias: Attention mask [batch_size, max_nodes, max_nodes] (1 = allow, 0 = mask)
            rel_pos: Relative position (shortest path) [batch_size, max_nodes, max_nodes]

        Returns:
            output: [batch_size, max_nodes, hidden_dim]
        """
        batch_size, max_nodes, hidden_dim = x.shape

        # Q, K, V projections
        q = self.q_proj(x)  # [batch_size, max_nodes, hidden_dim]
        k = self.k_proj(x)  # [batch_size, max_nodes, hidden_dim]
        v = self.v_proj(x)  # [batch_size, max_nodes, hidden_dim]

        # Reshape for multi-head attention
        q = q.view(batch_size, max_nodes, self.num_heads, self.head_dim).transpose(1, 2)  # [batch_size, num_heads, max_nodes, head_dim]
        k = k.view(batch_size, max_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, max_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [batch_size, num_heads, max_nodes, max_nodes]

        # Add relative position bias
        rel_pos_bias = self.rel_pos_bias(rel_pos)  # [batch_size, max_nodes, max_nodes, num_heads]
        rel_pos_bias = rel_pos_bias.permute(0, 3, 1, 2)  # [batch_size, num_heads, max_nodes, max_nodes]
        scores = scores + rel_pos_bias

        # Apply attention bias mask
        attn_bias = attn_bias.unsqueeze(1)  # [batch_size, 1, max_nodes, max_nodes]
        scores = scores.masked_fill(attn_bias == 0, float('-inf'))

        # Softmax
        attn_weights = F.softmax(scores, dim=-1)  # [batch_size, num_heads, max_nodes, max_nodes]
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, max_nodes, head_dim]

        # Reshape back
        output = output.transpose(1, 2).contiguous().view(batch_size, max_nodes, hidden_dim)

        # Output projection
        output = self.out_proj(output)

        return output


class TransformerLayer(nn.Module):
    """
    Single transformer layer with tree attention and feed-forward network.
    """

    def __init__(self, hidden_dim, num_heads, ffn_dim, dropout=0.1):
        super().__init__()

        self.attention = TreeAttention(hidden_dim, num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, attn_bias, rel_pos):
        """
        Args:
            x: [batch_size, max_nodes, hidden_dim]
            attn_bias: [batch_size, max_nodes, max_nodes]
            rel_pos: [batch_size, max_nodes, max_nodes]

        Returns:
            output: [batch_size, max_nodes, hidden_dim]
        """
        # Self-attention with residual
        attn_output = self.attention(x, attn_bias, rel_pos)
        x = self.norm1(x + attn_output)

        # Feed-forward with residual
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)

        return x


class QueryFormer(nn.Module):
    """
    QueryFormer: Tree Transformer for Query Plan Representation.

    Architecture:
    - Feature embedding layer
    - Super token (CLS-like)
    - Height encoding
    - 8 transformer layers with tree-aware attention
    - Output: Plan representation from super token
    """

    def __init__(
        self,
        num_node_types,
        hidden_dim=128,
        num_layers=8,
        num_heads=8,
        ffn_dim=512,
        max_depth=20,
        max_nodes=30,
        dropout=0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.max_nodes = max_nodes

        # Feature embedding
        self.feature_embed = FeatureEmbed(num_node_types, hidden_dim, max_depth)

        # Super token (CLS token for plan-level representation)
        self.super_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

        # Height encoding (position encoding based on tree height)
        self.height_embed = nn.Embedding(max_depth + 1, hidden_dim)

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerLayer(hidden_dim, num_heads, ffn_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, attn_bias, rel_pos, heights):
        """
        Args:
            x: Node features [batch_size, max_nodes, 5]
            attn_bias: Attention bias [batch_size, max_nodes, max_nodes]
            rel_pos: Relative position [batch_size, max_nodes, max_nodes]
            heights: Node heights [batch_size, max_nodes]

        Returns:
            plan_repr: Plan-level representation [batch_size, hidden_dim]
            node_repr: Node-level representations [batch_size, max_nodes, hidden_dim]
        """
        batch_size = x.size(0)

        # Embed features
        node_embeddings = self.feature_embed(x)  # [batch_size, max_nodes, hidden_dim]

        # Add height encoding
        height_encoding = self.height_embed(heights.long())  # [batch_size, max_nodes, hidden_dim]
        node_embeddings = node_embeddings + height_encoding

        # Prepend super token
        super_tokens = self.super_token.expand(batch_size, -1, -1)  # [batch_size, 1, hidden_dim]
        embeddings = torch.cat([super_tokens, node_embeddings], dim=1)  # [batch_size, max_nodes + 1, hidden_dim]

        # Expand attention bias and rel_pos for super token
        # Super token can attend to all nodes
        attn_bias_expanded = self._expand_for_super_token(attn_bias)  # [batch_size, max_nodes + 1, max_nodes + 1]
        rel_pos_expanded = self._expand_for_super_token(rel_pos)  # [batch_size, max_nodes + 1, max_nodes + 1]

        # Pass through transformer layers
        for layer in self.layers:
            embeddings = layer(embeddings, attn_bias_expanded, rel_pos_expanded)

        # Final layer norm
        embeddings = self.final_norm(embeddings)

        # Extract super token representation (plan-level)
        plan_repr = embeddings[:, 0, :]  # [batch_size, hidden_dim]

        # Extract node representations
        node_repr = embeddings[:, 1:, :]  # [batch_size, max_nodes, hidden_dim]

        return plan_repr, node_repr

    def _expand_for_super_token(self, matrix):
        """
        Expand attention bias or rel_pos matrix to include super token.

        The super token:
        - Can attend to all nodes (row of 1s)
        - All nodes can attend to it (column of 1s)
        - Can attend to itself (diagonal = 1)

        Args:
            matrix: [batch_size, max_nodes, max_nodes]

        Returns:
            expanded: [batch_size, max_nodes + 1, max_nodes + 1]
        """
        batch_size, max_nodes, _ = matrix.shape

        # Create expanded matrix
        expanded = torch.ones(batch_size, max_nodes + 1, max_nodes + 1, dtype=matrix.dtype, device=matrix.device)

        # Fill in original matrix (bottom-right)
        expanded[:, 1:, 1:] = matrix

        # Super token position (0, 0) already set to 1
        # First row and column already set to 1

        return expanded


class CostPredictor(nn.Module):
    """
    Regression head for cost prediction (pre-training task).

    Takes plan representation and predicts execution time.
    """

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()

        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, plan_repr):
        """
        Args:
            plan_repr: Plan representation [batch_size, hidden_dim]

        Returns:
            cost: Predicted cost [batch_size, 1]
        """
        return self.predictor(plan_repr)


class QueryFormerCostModel(nn.Module):
    """
    Complete model for cost prediction pre-training.

    Combines QueryFormer encoder with cost prediction head.
    """

    def __init__(
        self,
        num_node_types,
        hidden_dim=128,
        num_layers=8,
        num_heads=8,
        ffn_dim=512,
        max_depth=20,
        max_nodes=30,
        dropout=0.1,
    ):
        super().__init__()

        self.encoder = QueryFormer(
            num_node_types=num_node_types,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            max_depth=max_depth,
            max_nodes=max_nodes,
            dropout=dropout,
        )

        self.cost_head = CostPredictor(hidden_dim, dropout)

    def forward(self, x, attn_bias, rel_pos, heights):
        """
        Args:
            x: Node features [batch_size, max_nodes, 5]
            attn_bias: Attention bias [batch_size, max_nodes, max_nodes]
            rel_pos: Relative position [batch_size, max_nodes, max_nodes]
            heights: Node heights [batch_size, max_nodes]

        Returns:
            cost_pred: Predicted cost [batch_size, 1]
        """
        plan_repr, _ = self.encoder(x, attn_bias, rel_pos, heights)
        cost_pred = self.cost_head(plan_repr)
        return cost_pred


if __name__ == '__main__':
    # Test model
    print("Testing QueryFormer model...")

    # Model parameters
    num_node_types = 50
    hidden_dim = 128
    num_layers = 8
    num_heads = 8
    ffn_dim = 512
    max_nodes = 30
    batch_size = 4

    # Create model
    model = QueryFormerCostModel(
        num_node_types=num_node_types,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        max_nodes=max_nodes,
    )

    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Create dummy inputs
    x = torch.randn(batch_size, max_nodes, 5)
    attn_bias = torch.ones(batch_size, max_nodes, max_nodes)
    rel_pos = torch.randint(0, max_nodes, (batch_size, max_nodes, max_nodes))
    heights = torch.randint(0, 10, (batch_size, max_nodes))

    # Forward pass
    with torch.no_grad():
        cost_pred = model(x, attn_bias, rel_pos, heights)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {cost_pred.shape}")
    print(f"Cost predictions: {cost_pred.squeeze()}")

    print("\nModel test passed!")
