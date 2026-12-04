"""Core steering, KV-cache patching, and conflict detection for non_gpu_execution."""

from src.engine.conflict_detector import (
    DEFAULT_DETECTOR_ARTIFACT,
    GateDecision,
    LatentConflictDetector,
    TriStateAction,
)
from src.engine.kv_patcher import (
    SurgicalKVPatcher,
    get_cache_key_tensor,
    get_cache_value_tensor,
)
from src.engine.vector_builder import (
    DEFAULT_STEER_VECTOR_PATH,
    SVDSteeringVectorBuilder,
    load_contrastive_pairs,
    load_steering_vector,
)

__all__ = [
    "DEFAULT_DETECTOR_ARTIFACT",
    "DEFAULT_STEER_VECTOR_PATH",
    "GateDecision",
    "LatentConflictDetector",
    "SVDSteeringVectorBuilder",
    "SurgicalKVPatcher",
    "TriStateAction",
    "get_cache_key_tensor",
    "get_cache_value_tensor",
    "load_contrastive_pairs",
    "load_steering_vector",
]
