"""
Spider dataset adapter for QueryFormer.

Reads plan variants from spider_plan_variants.json and converts them to
tree-structured features compatible with QueryFormer architecture.
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils import floyd_warshall_rewrite, pad_1d_unsqueeze, pad_2d_unsqueeze, pad_attn_bias_unsqueeze, pad_rel_pos_unsqueeze


class SpiderPlanDataset(Dataset):
    """
    Dataset for Spider plan variants with QueryFormer-style features.

    Each plan is converted to:
    - x: Node features [max_nodes, num_features]
    - attn_bias: Tree-aware attention bias [max_nodes, max_nodes]
    - rel_pos: Relative position encoding [max_nodes, max_nodes]
    - heights: Node heights in tree [max_nodes]
    - label: Execution time (ms)
    """

    def __init__(self, data_file, max_nodes=30, normalize=True):
        """
        Args:
            data_file: Path to spider_plan_variants.json
            max_nodes: Maximum nodes to pad to
            normalize: Whether to normalize numeric features
        """
        self.max_nodes = max_nodes
        self.normalize = normalize

        # Load data
        print(f"Loading data from {data_file}...")
        with open(data_file, 'r') as f:
            self.data = json.load(f)

        # Build flat list of (db_id, question, variant)
        self.samples = []
        for entry in self.data:
            db_id = entry['db_id']
            question = entry['question']
            for variant in entry['variants']:
                self.samples.append({
                    'db_id': db_id,
                    'question': question,
                    'variant': variant,
                })

        print(f"Loaded {len(self.samples)} plan variants")

        # Build vocabularies
        self._build_vocabularies()

        # Compute normalization stats
        if self.normalize:
            self._compute_normalization_stats()

    def _build_vocabularies(self):
        """Build vocabularies for categorical features."""
        node_types = set()

        for sample in self.samples:
            plan = sample['variant']['plan']['Plan']
            self._collect_node_types(plan, node_types)

        # Create type vocabulary (sorted for determinism)
        node_types = sorted(list(node_types))
        self.node_type_vocab = {t: i for i, t in enumerate(node_types)}
        self.num_node_types = len(self.node_type_vocab)

        print(f"Found {self.num_node_types} unique node types")

    def _collect_node_types(self, node, node_types):
        """Recursively collect all node types from plan tree."""
        node_type = node.get('Node Type', 'Unknown')
        node_types.add(node_type)

        if 'Plans' in node:
            for child in node['Plans']:
                self._collect_node_types(child, node_types)

    def _compute_normalization_stats(self):
        """Compute mean/std for numeric features."""
        all_features = []

        for sample in self.samples:
            plan = sample['variant']['plan']['Plan']
            nodes = []
            self._extract_nodes(plan, nodes)

            for node_info in nodes:
                features = self._extract_node_features(node_info['node'])
                all_features.append(features)

        all_features = np.array(all_features)

        # Compute stats (avoiding division by zero)
        self.feature_mean = np.mean(all_features, axis=0)
        self.feature_std = np.std(all_features, axis=0) + 1e-8

        print(f"Feature stats - mean: {self.feature_mean}, std: {self.feature_std}")

    def _extract_nodes(self, node, nodes, parent_idx=None):
        """
        Recursively extract nodes from plan tree.
        Returns list of (node_dict, parent_idx) tuples.
        """
        current_idx = len(nodes)
        nodes.append({
            'node': node,
            'parent_idx': parent_idx,
        })

        if 'Plans' in node:
            for child in node['Plans']:
                self._extract_nodes(child, nodes, parent_idx=current_idx)

    def _extract_node_features(self, node):
        """
        Extract numeric features from a node.
        Returns: [rows, cost, width] (3 features)
        """
        plan_rows = node.get('Plan Rows', 0)
        total_cost = node.get('Total Cost', 0)
        plan_width = node.get('Plan Width', 0)

        # Use log1p for better scale
        return np.array([
            np.log1p(plan_rows),
            np.log1p(total_cost),
            np.log1p(plan_width),
        ], dtype=np.float32)

    def _build_adjacency_matrix(self, nodes):
        """Build adjacency matrix from parent pointers."""
        n = len(nodes)
        adj = np.zeros((n, n), dtype=bool)

        for i, node_info in enumerate(nodes):
            parent_idx = node_info['parent_idx']
            if parent_idx is not None:
                # Directed edge from parent to child
                adj[parent_idx, i] = True
                # Also add reverse edge for bidirectional
                adj[i, parent_idx] = True

        return adj

    def _compute_heights(self, nodes):
        """Compute height of each node in tree (distance from root)."""
        heights = np.zeros(len(nodes), dtype=np.int32)

        for i, node_info in enumerate(nodes):
            parent_idx = node_info['parent_idx']
            if parent_idx is None:
                heights[i] = 0  # Root
            else:
                heights[i] = heights[parent_idx] + 1

        return heights

    def _build_features(self, plan):
        """
        Build all features for a plan tree.

        Returns:
            x: Node features [num_nodes, num_features]
            attn_bias: Attention bias [num_nodes, num_nodes]
            rel_pos: Relative position [num_nodes, num_nodes]
            heights: Node heights [num_nodes]
        """
        # Extract nodes
        nodes = []
        self._extract_nodes(plan, nodes)

        num_nodes = len(nodes)

        # Build node type features (one-hot)
        node_types = np.zeros(num_nodes, dtype=np.int64)
        for i, node_info in enumerate(nodes):
            node_type = node_info['node'].get('Node Type', 'Unknown')
            node_types[i] = self.node_type_vocab.get(node_type, 0)

        # Build numeric features
        numeric_features = np.zeros((num_nodes, 3), dtype=np.float32)
        for i, node_info in enumerate(nodes):
            features = self._extract_node_features(node_info['node'])
            if self.normalize:
                features = (features - self.feature_mean) / self.feature_std
            numeric_features[i] = features

        # Build depths (same as heights for our purposes)
        depths = self._compute_heights(nodes)

        # Combine features: [node_type, depth, rows, cost, width]
        x = np.concatenate([
            node_types.reshape(-1, 1),
            depths.reshape(-1, 1),
            numeric_features,
        ], axis=1).astype(np.float32)

        # Build adjacency matrix and compute shortest paths
        adj = self._build_adjacency_matrix(nodes)
        rel_pos = floyd_warshall_rewrite(adj)

        # Build attention bias (binary: connected or not)
        # In QueryFormer, attention bias is used to mask attention
        # We use shortest path distance for this
        attn_bias = (rel_pos < num_nodes).astype(np.float32)

        # Heights
        heights = depths.astype(np.int64)

        return (
            torch.from_numpy(x),
            torch.from_numpy(attn_bias),
            torch.from_numpy(rel_pos).long(),
            torch.from_numpy(heights),
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Returns:
            x: Node features [max_nodes, 5]
            attn_bias: Attention bias [max_nodes, max_nodes]
            rel_pos: Relative position [max_nodes, max_nodes]
            heights: Node heights [max_nodes]
            label: Execution time (ms)
        """
        sample = self.samples[idx]
        plan = sample['variant']['plan']['Plan']
        label = sample['variant']['latency_ms']

        # Build features
        x, attn_bias, rel_pos, heights = self._build_features(plan)

        # Pad to max_nodes
        x = pad_2d_unsqueeze(x, self.max_nodes)
        attn_bias = pad_attn_bias_unsqueeze(attn_bias, self.max_nodes)
        rel_pos = pad_rel_pos_unsqueeze(rel_pos, self.max_nodes)
        heights = pad_1d_unsqueeze(heights, self.max_nodes)

        # Remove batch dimension (added by padding functions)
        x = x.squeeze(0)
        attn_bias = attn_bias.squeeze(0)
        rel_pos = rel_pos.squeeze(0)
        heights = heights.squeeze(0)

        return {
            'x': x,
            'attn_bias': attn_bias,
            'rel_pos': rel_pos,
            'heights': heights,
            'label': torch.tensor(label, dtype=torch.float32),
        }


class SpiderRankingDataset(Dataset):
    """
    Dataset for pairwise ranking from pre-processed tensors.

    Loads data from spider_ranking_tensors.pt which contains:
    - plan1_x, plan2_x (node features, already padded)
    - plan1_attn_bias, plan2_attn_bias (tree attention masks)
    - plan1_rel_pos, plan2_rel_pos (Floyd-Warshall shortest paths)
    - plan1_heights, plan2_heights (node depths)
    - labels (1 if plan1 is better, 0 otherwise)
    """

    def __init__(self, tensor_file):
        """
        Args:
            tensor_file: Path to spider_ranking_tensors.pt
        """
        print(f"Loading ranking tensors from {tensor_file}...")
        data = torch.load(tensor_file, map_location='cpu', weights_only=False)

        # Check if we have the new format with tree structure
        if 'plan1_x' in data:
            # New format with proper tree structure
            self.plan1_x = data['plan1_x']
            self.plan1_attn_bias = data['plan1_attn_bias']
            self.plan1_rel_pos = data['plan1_rel_pos']
            self.plan1_heights = data['plan1_heights']

            self.plan2_x = data['plan2_x']
            self.plan2_attn_bias = data['plan2_attn_bias']
            self.plan2_rel_pos = data['plan2_rel_pos']
            self.plan2_heights = data['plan2_heights']

            self.labels = data['labels']
            print(f"Loaded {len(self.labels)} ranking pairs (new format with tree structure)")
        else:
            # Old format - need to reconstruct tree structure
            print("WARNING: Old tensor format detected without tree structure!")
            print("This will cause poor training results.")
            print("Please regenerate tensors using: python -m cross_plan_ranker.dataset --mode create_ranking")

            # Combine op_ids, depths, and features into x tensor
            self.plan1_x = torch.cat([
                data['plan_a_op_ids'].unsqueeze(-1).float(),
                data['plan_a_depths'].unsqueeze(-1).float(),
                data['plan_a_features'][:, :, :3],
            ], dim=-1)

            self.plan2_x = torch.cat([
                data['plan_b_op_ids'].unsqueeze(-1).float(),
                data['plan_b_depths'].unsqueeze(-1).float(),
                data['plan_b_features'][:, :, :3],
            ], dim=-1)

            max_nodes = self.plan1_x.size(1)
            N = len(self.plan1_x)

            # Create default attention bias and rel_pos (THIS IS WRONG but necessary for old format)
            self.plan1_attn_bias = torch.ones(N, max_nodes, max_nodes)  # Allow all attention
            self.plan2_attn_bias = torch.ones(N, max_nodes, max_nodes)

            # Use depth difference as proxy for rel_pos (NOT ideal)
            self.plan1_rel_pos = torch.zeros(N, max_nodes, max_nodes, dtype=torch.long)
            self.plan2_rel_pos = torch.zeros(N, max_nodes, max_nodes, dtype=torch.long)

            self.plan1_heights = data['plan_a_depths']
            self.plan2_heights = data['plan_b_depths']

            self.labels = data['labels']
            print(f"Loaded {len(self.labels)} ranking pairs (old format - PLEASE REGENERATE)")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        """
        Returns two plans and a label indicating which is better.
        """
        return {
            'plan1': {
                'x': self.plan1_x[idx],
                'attn_bias': self.plan1_attn_bias[idx],
                'rel_pos': self.plan1_rel_pos[idx],
                'heights': self.plan1_heights[idx],
            },
            'plan2': {
                'x': self.plan2_x[idx],
                'attn_bias': self.plan2_attn_bias[idx],
                'rel_pos': self.plan2_rel_pos[idx],
                'heights': self.plan2_heights[idx],
            },
            'label': self.labels[idx],
        }


def create_ranking_tensors(data_file, output_file, max_nodes=30):
    """
    Create pre-processed ranking tensors from spider_plan_variants.json.

    This creates all pairwise comparisons within each question group.
    Includes proper tree structure (attn_bias, rel_pos) for QueryFormer.
    """
    from tqdm import tqdm

    print(f"Creating ranking tensors from {data_file}...")
    print(f"This includes tree structure (attn_bias, rel_pos) for QueryFormer!")

    # Load dataset to get vocabularies
    dataset = SpiderPlanDataset(data_file, max_nodes=max_nodes)

    # Group variants by question
    question_groups = {}
    for sample in dataset.samples:
        key = (sample['db_id'], sample['question'])
        if key not in question_groups:
            question_groups[key] = []
        question_groups[key].append(sample)

    print(f"Found {len(question_groups)} unique questions")

    # Count total pairs
    total_pairs = sum(len(v) * (len(v) - 1) // 2 for v in question_groups.values())
    print(f"Will create {total_pairs} pairwise comparisons")

    # Create pairwise comparisons
    all_plan1_x = []
    all_plan1_attn_bias = []
    all_plan1_rel_pos = []
    all_plan1_heights = []

    all_plan2_x = []
    all_plan2_attn_bias = []
    all_plan2_rel_pos = []
    all_plan2_heights = []

    all_labels = []

    # Progress bar
    pbar = tqdm(total=total_pairs, desc="Creating pairs")

    for question_key, variants in question_groups.items():
        # Create all pairs
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                var1 = variants[i]
                var2 = variants[j]

                # Build features (includes tree structure!)
                plan1 = var1['variant']['plan']['Plan']
                plan2 = var2['variant']['plan']['Plan']

                x1, attn1, rel1, h1 = dataset._build_features(plan1)
                x2, attn2, rel2, h2 = dataset._build_features(plan2)

                # Pad
                x1 = pad_2d_unsqueeze(x1, max_nodes).squeeze(0)
                attn1 = pad_attn_bias_unsqueeze(attn1, max_nodes).squeeze(0)
                rel1 = pad_rel_pos_unsqueeze(rel1, max_nodes).squeeze(0)
                h1 = pad_1d_unsqueeze(h1, max_nodes).squeeze(0)

                x2 = pad_2d_unsqueeze(x2, max_nodes).squeeze(0)
                attn2 = pad_attn_bias_unsqueeze(attn2, max_nodes).squeeze(0)
                rel2 = pad_rel_pos_unsqueeze(rel2, max_nodes).squeeze(0)
                h2 = pad_1d_unsqueeze(h2, max_nodes).squeeze(0)

                # Skip pairs with identical features (can't learn from these)
                if torch.equal(x1, x2):
                    pbar.update(1)
                    continue

                # Label: 1 if plan1 is better (lower latency), 0 otherwise
                label = 1.0 if var1['variant']['latency_ms'] < var2['variant']['latency_ms'] else 0.0

                all_plan1_x.append(x1)
                all_plan1_attn_bias.append(attn1)
                all_plan1_rel_pos.append(rel1)
                all_plan1_heights.append(h1)

                all_plan2_x.append(x2)
                all_plan2_attn_bias.append(attn2)
                all_plan2_rel_pos.append(rel2)
                all_plan2_heights.append(h2)

                all_labels.append(label)
                pbar.update(1)

    pbar.close()
    print(f"Created {len(all_labels)} pairwise comparisons")

    # Stack into tensors
    ranking_data = {
        'plan1_x': torch.stack(all_plan1_x),
        'plan1_attn_bias': torch.stack(all_plan1_attn_bias),
        'plan1_rel_pos': torch.stack(all_plan1_rel_pos),
        'plan1_heights': torch.stack(all_plan1_heights),

        'plan2_x': torch.stack(all_plan2_x),
        'plan2_attn_bias': torch.stack(all_plan2_attn_bias),
        'plan2_rel_pos': torch.stack(all_plan2_rel_pos),
        'plan2_heights': torch.stack(all_plan2_heights),

        'labels': torch.tensor(all_labels, dtype=torch.float32),

        'vocab': {
            'node_type_vocab': dataset.node_type_vocab,
            'num_node_types': dataset.num_node_types,
        }
    }

    # Save
    torch.save(ranking_data, output_file)
    print(f"Saved ranking tensors to {output_file}")
    print(f"Shapes: plan1_x={ranking_data['plan1_x'].shape}, labels={ranking_data['labels'].shape}")

    return ranking_data


if __name__ == '__main__':
    # Test dataset loading
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', type=str, default='data/spider_plan_variants.json')
    parser.add_argument('--output_file', type=str, default='data/processed_tensors/spider_ranking_tensors.pt')
    parser.add_argument('--max_nodes', type=int, default=30)
    parser.add_argument('--mode', type=str, choices=['test', 'create_ranking'], default='test')
    args = parser.parse_args()

    if args.mode == 'test':
        # Test dataset
        dataset = SpiderPlanDataset(args.data_file, max_nodes=args.max_nodes)
        print(f"\nDataset size: {len(dataset)}")
        print(f"Node type vocab size: {dataset.num_node_types}")

        # Get a sample
        sample = dataset[0]
        print(f"\nSample 0:")
        print(f"  x shape: {sample['x'].shape}")
        print(f"  attn_bias shape: {sample['attn_bias'].shape}")
        print(f"  rel_pos shape: {sample['rel_pos'].shape}")
        print(f"  heights shape: {sample['heights'].shape}")
        print(f"  label: {sample['label']}")

    elif args.mode == 'create_ranking':
        # Create ranking tensors
        create_ranking_tensors(args.data_file, args.output_file, max_nodes=args.max_nodes)
