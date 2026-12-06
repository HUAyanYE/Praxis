"""Memory metabolism layer: deterministic Reducer, ContextPacker, and async Projector."""

from praxis.memory.context_packer import (
    BASE_KERNEL_SYSTEM_PROMPT,
    pack_main_epoch_prefix,
    render_l1_view,
)
from praxis.memory.projector import (
    Projector,
    ProjectRunSummary,
    RebuildSummary,
    StateDiffItem,
    compute_state_diff,
)
from praxis.memory.reducer import ReduceResult, RejectedOp, reduce_state

__all__ = [
    "BASE_KERNEL_SYSTEM_PROMPT",
    "ProjectRunSummary",
    "Projector",
    "RebuildSummary",
    "ReduceResult",
    "RejectedOp",
    "StateDiffItem",
    "compute_state_diff",
    "pack_main_epoch_prefix",
    "reduce_state",
    "render_l1_view",
]
