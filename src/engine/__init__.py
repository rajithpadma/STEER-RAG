"""Core steering, KV-cache patching, and conflict detection modules."""

from src.engine.conflict_detector import (
    DualBeliefMLP,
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
    SVDSteeringVectorBuilder,
    load_contrastive_pairs,
    load_steering_vector,
)
from src.engine.verifier import (
    MultiSourceCorroborator,
    NLIVerifier,
    SemanticClusterer,
    is_explicit_abstention,
)

__all__ = [
    "DualBeliefMLP",
    "GateDecision",
    "LatentConflictDetector",
    "MultiSourceCorroborator",
    "NLIVerifier",
    "SVDSteeringVectorBuilder",
    "SemanticClusterer",
    "SurgicalKVPatcher",
    "TriStateAction",
    "get_cache_key_tensor",
    "get_cache_value_tensor",
    "is_explicit_abstention",
    "load_contrastive_pairs",
    "load_steering_vector",
]
