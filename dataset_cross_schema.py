"""
Spider dataset adapter for QueryFormer with cross-schema split support.

This version adds schema filtering to properly split train/test by database schema.
"""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils import floyd_warshall_rewrite, pad_1d_unsqueeze, pad_2d_unsqueeze, pad_attn_bias_unsqueeze, pad_rel_pos_unsqueeze


def load_schema_split(split_file='data/cross_schema_split.json'):
    """Load the cross-schema train/test split."""
    with open(split_file, 'r') as f:
        split_info = json.load(f)
    return set(split_info['train_schemas']), set(split_info['test_schemas'])


class SpiderPlanDatasetCrossSchema(Dataset):
    """
    Dataset for Spider plan variants with QueryFormer-style features.
    Supports filtering by schema for proper cross-schema evaluation.

    Each plan is converted to:
    - x: Node features [max_nodes, num_features]
    - attn_bias: Tree-aware attention bias [max_nodes, max_nodes]
    - rel_pos: Relative position encoding [max_nodes, max_nodes]
    - heights: Node heights in tree [max_nodes]
    - label: Execution time (ms)
    """

    def __init__(self, data_file, max_nodes=30, normalize=True, schema_filter=None):
        """
        Args:
            data_file: Path to spider_plan_variants.json
            max_nodes: Maximum nodes to pad to
            normalize: Whether to normalize numeric features
            schema_filter: Optional set/list of schema names to include (for cross-schema split)
        """
        self.max_nodes = max_nodes
        self.normalize = normalize
        self.schema_filter = set(schema_filter) if schema_filter else None

        # Load data
        print(f"Loading data from {data_file}...")
        with open(data_file, 'r') as f:
            self.data = json.load(f)

        # Build flat list of (db_id, question, variant)
        self.samples = []
        schemas_included = set()
        for entry in self.data:
            db_id = entry['db_id']

            # Apply schema filter if specified
            if self.schema_filter and db_id not in self.schema_filter:
                continue

            schemas_included.add(db_id)
            question = entry['question']
            for variant in entry['variants']:
                self.samples.append({
                    'db_id': db_id,
                    'question': question,
                    'variant': variant,
                })

        if self.schema_filter:
            print(f"Loaded {len(self.samples)} plan variants from {len(schemas_included)} schemas")
            print(f"  (filtered from {len(self.schema_filter)} requested schemas)")
        else:
            print(f"Loaded {len(self.samples)} plan variants from {len(schemas_included)} schemas")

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


def create_ranking_tensors_cross_schema(data_file, output_file, max_nodes=30, schema_filter=None,
                                         use_vocab_from=None, use_norm_stats_from=None):
    """
    Create pre-processed ranking tensors from spider_plan_variants.json.
    Supports filtering by schema for proper cross-schema evaluation.

    This creates all pairwise comparisons within each question group.
    Includes proper tree structure (attn_bias, rel_pos) for QueryFormer.

    Args:
        data_file: Path to spider_plan_variants.json
        output_file: Where to save the tensors
        max_nodes: Maximum nodes in plan tree
        schema_filter: Optional set of schemas to include
        use_vocab_from: Optional path to existing tensor file to copy vocabulary from
        use_norm_stats_from: Optional path to existing tensor file to copy normalization stats from
    """
    from tqdm import tqdm

    print(f"Creating ranking tensors from {data_file}...")
    if schema_filter:
        print(f"Filtering to {len(schema_filter)} schemas")
    print(f"This includes tree structure (attn_bias, rel_pos) for QueryFormer!")

    # Load dataset to get vocabularies
    dataset = SpiderPlanDatasetCrossSchema(data_file, max_nodes=max_nodes, schema_filter=schema_filter)

    # If using external vocabulary, override the dataset's vocabulary
    if use_vocab_from:
        print(f"Loading vocabulary from {use_vocab_from}...")
        source_data = torch.load(use_vocab_from, map_location='cpu', weights_only=False)
        dataset.node_type_vocab = source_data['vocab']['node_type_vocab']
        dataset.num_node_types = source_data['vocab']['num_node_types']
        print(f"Using vocabulary with {dataset.num_node_types} node types")

    # If using external normalization stats, override
    if use_norm_stats_from:
        print(f"Loading normalization stats from {use_norm_stats_from}...")
        source_data = torch.load(use_norm_stats_from, map_location='cpu', weights_only=False)
        if 'feature_mean' in source_data:
            dataset.feature_mean = source_data['feature_mean']
            dataset.feature_std = source_data['feature_std']
            print(f"Using normalization stats: mean={dataset.feature_mean}, std={dataset.feature_std}")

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
    print(f"Will create up to {total_pairs} pairwise comparisons")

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
    print(f"Created {len(all_labels)} pairwise comparisons (after filtering identical pairs)")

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
        },

        # Save normalization stats for reuse
        'feature_mean': dataset.feature_mean,
        'feature_std': dataset.feature_std,
    }

    # Save
    torch.save(ranking_data, output_file)
    print(f"Saved ranking tensors to {output_file}")
    print(f"Shapes: plan1_x={ranking_data['plan1_x'].shape}, labels={ranking_data['labels'].shape}")

    return ranking_data


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', type=str, default='data/spider_plan_variants.json')
    parser.add_argument('--split_file', type=str, default='data/cross_schema_split.json')
    parser.add_argument('--output_dir', type=str, default='data/processed_tensors')
    parser.add_argument('--max_nodes', type=int, default=30)
    parser.add_argument('--mode', type=str, choices=['test', 'create_train', 'create_test', 'create_both'],
                        default='create_both')
    args = parser.parse_args()

    # Load schema split
    train_schemas, test_schemas = load_schema_split(args.split_file)
    print(f"Train schemas: {len(train_schemas)}")
    print(f"Test schemas: {len(test_schemas)}")

    train_tensor_path = f"{args.output_dir}/spider_ranking_tensors_cross_schema_train.pt"

    if args.mode == 'test':
        # Test dataset loading
        print("\n--- Testing train dataset ---")
        train_dataset = SpiderPlanDatasetCrossSchema(
            args.data_file, max_nodes=args.max_nodes, schema_filter=train_schemas
        )
        print(f"Train dataset size: {len(train_dataset)}")

        print("\n--- Testing test dataset ---")
        test_dataset = SpiderPlanDatasetCrossSchema(
            args.data_file, max_nodes=args.max_nodes, schema_filter=test_schemas
        )
        print(f"Test dataset size: {len(test_dataset)}")

    if args.mode in ['create_train', 'create_both']:
        print("\n--- Creating train ranking tensors ---")
        create_ranking_tensors_cross_schema(
            args.data_file,
            train_tensor_path,
            max_nodes=args.max_nodes,
            schema_filter=train_schemas,
        )

    if args.mode in ['create_test', 'create_both']:
        print("\n--- Creating test ranking tensors ---")
        # Use vocabulary and normalization from train tensors!
        create_ranking_tensors_cross_schema(
            args.data_file,
            f"{args.output_dir}/spider_ranking_tensors_cross_schema_test.pt",
            max_nodes=args.max_nodes,
            schema_filter=test_schemas,
            use_vocab_from=train_tensor_path,
            use_norm_stats_from=train_tensor_path,
        )
