"""
QueryFormer-based query plan ranking system with LoRA transfer learning.

This package implements a complete pipeline for ranking query execution plans:
1. Pre-training on cost prediction (regression)
2. Fine-tuning on pairwise ranking with LoRA adapters
"""

from .utils import (
    floyd_warshall_rewrite,
    Normalizer,
    q_error,
    set_seed,
)

from .dataset import (
    SpiderPlanDataset,
    SpiderRankingDataset,
    create_ranking_tensors,
)

from .model import (
    FeatureEmbed,
    TreeAttention,
    TransformerLayer,
    QueryFormer,
    CostPredictor,
    QueryFormerCostModel,
)

from .lora_ranking import (
    LoRALayer,
    LinearWithLoRA,
    apply_lora_to_attention,
    freeze_queryformer,
    get_trainable_params,
    RankingHead,
    QueryFormerRanking,
    load_pretrained_encoder,
    create_ranking_model_from_pretrained,
)

__version__ = '1.0.0'

__all__ = [
    # Utils
    'floyd_warshall_rewrite',
    'Normalizer',
    'q_error',
    'set_seed',

    # Dataset
    'SpiderPlanDataset',
    'SpiderRankingDataset',
    'create_ranking_tensors',

    # Model
    'FeatureEmbed',
    'TreeAttention',
    'TransformerLayer',
    'QueryFormer',
    'CostPredictor',
    'QueryFormerCostModel',

    # LoRA & Ranking
    'LoRALayer',
    'LinearWithLoRA',
    'apply_lora_to_attention',
    'freeze_queryformer',
    'get_trainable_params',
    'RankingHead',
    'QueryFormerRanking',
    'load_pretrained_encoder',
    'create_ranking_model_from_pretrained',
]
