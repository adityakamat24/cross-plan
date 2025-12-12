"""
Utility functions for QueryFormer-based ranking
"""
import torch
import torch.nn.functional as F
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import floyd_warshall


def floyd_warshall_rewrite(adjacency_matrix):
    """
    Compute shortest paths between all nodes using Floyd-Warshall algorithm.

    Args:
        adjacency_matrix: numpy boolean array [N, N]

    Returns:
        shortest_paths: numpy array [N, N] with shortest path distances
    """
    num_nodes = adjacency_matrix.shape[0]

    # Convert to distance matrix: 1 for edges, inf for no edges
    dist = np.where(adjacency_matrix, 1, np.inf)
    np.fill_diagonal(dist, 0)

    # Floyd-Warshall
    for k in range(num_nodes):
        for i in range(num_nodes):
            for j in range(num_nodes):
                dist[i, j] = min(dist[i, j], dist[i, k] + dist[k, j])

    # Replace inf with large number
    dist[dist == np.inf] = num_nodes

    return dist.astype(np.int32)


def pad_1d_unsqueeze(x, max_len):
    """Pad 1D tensor to max_len and add batch dimension."""
    x = x[:max_len]
    x_len = len(x)
    padded = torch.zeros(max_len, dtype=x.dtype)
    padded[:x_len] = x
    return padded.unsqueeze(0)


def pad_2d_unsqueeze(x, max_len):
    """Pad 2D tensor to max_len and add batch dimension."""
    x = x[:max_len]
    x_len, x_dim = x.shape
    padded = torch.zeros((max_len, x_dim), dtype=x.dtype)
    padded[:x_len, :] = x
    return padded.unsqueeze(0)


def pad_attn_bias_unsqueeze(x, max_len):
    """Pad attention bias to max_len and add batch dimension."""
    x_len = x.size(0)
    padded = torch.zeros((max_len, max_len), dtype=x.dtype)
    padded[:x_len, :x_len] = x
    return padded.unsqueeze(0)


def pad_rel_pos_unsqueeze(x, max_len):
    """Pad relative position matrix to max_len and add batch dimension."""
    x_len = x.shape[0]
    padded = torch.zeros((max_len, max_len), dtype=x.dtype)
    padded[:x_len, :x_len] = x
    return padded.unsqueeze(0)


class Normalizer:
    """Normalize and unnormalize labels for training."""

    def __init__(self, min_val=None, max_val=None, log_scale=True):
        self.min_val = min_val
        self.max_val = max_val
        self.log_scale = log_scale

    def normalize_labels(self, labels):
        """Normalize labels to [0, 1] range."""
        labels = np.array(labels, dtype=np.float32)

        if self.log_scale:
            labels = np.log1p(labels)

        if self.min_val is None:
            self.min_val = labels.min()
        if self.max_val is None:
            self.max_val = labels.max()

        # Normalize to [0, 1]
        if self.max_val > self.min_val:
            labels = (labels - self.min_val) / (self.max_val - self.min_val)

        return labels

    def unnormalize_labels(self, labels):
        """Unnormalize labels back to original scale."""
        labels = np.array(labels, dtype=np.float32)

        # Denormalize from [0, 1]
        if self.max_val > self.min_val:
            labels = labels * (self.max_val - self.min_val) + self.min_val

        if self.log_scale:
            labels = np.expm1(labels)

        return labels


def q_error(preds, actuals):
    """
    Compute Q-error: max(pred/actual, actual/pred).
    Standard metric for query cost estimation.
    """
    qerrors = []
    for pred, actual in zip(preds, actuals):
        if pred > actual:
            qerrors.append(pred / actual)
        else:
            qerrors.append(actual / pred)

    qerrors = np.array(qerrors)
    return {
        'q_median': np.median(qerrors),
        'q_90': np.percentile(qerrors, 90),
        'q_95': np.percentile(qerrors, 95),
        'q_99': np.percentile(qerrors, 99),
        'q_mean': np.mean(qerrors),
    }


def set_seed(seed=42):
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
