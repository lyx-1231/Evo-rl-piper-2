"""Insert-ring-onto-peg task profile.

VLAC progress monitoring works with a task-specific reference video/images.
SAM2 verification uses the dedicated online ring-on-peg worker
(`scripts/grounded_ring_on_peg_worker.py`) based on static peg/base geometry and
ring tracking.

Recovery diagnosis uses a single recovery primitive covering uninserted/dropped
ring states (`RING_GRASP_OR_INSERT_FAILED` -> `REGRASP_RING_AND_INSERT_ONTO_PEG`)
together with VLM failure verification (`NO_CLEAR_FAILURE` / `UNCERTAIN_FAILURE`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

PROFILE_ID = "insert_ring_onto_peg"
DEFAULT_TASK = "Insert the ring onto the peg."

FAILURE_REASONS = frozenset(
    {
        "RING_ON_TABLE_UNINSERTED",
        "RING_ON_OR_AGAINST_BASE",
        "NO_CLEAR_FAILURE",
        "UNCERTAIN_FAILURE",
    }
)

RECOVERY_LANGUAGES: dict[str, str] = {
    "REGRASP_RING_AND_INSERT_ONTO_PEG": (
        "Align the gripper above the ring on the table, grasp the ring, and insert it onto the peg."
    ),
    "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG": (
        "Grasp the ring from the side away from the base and peg to avoid collision, lift it, and insert it onto the peg."
    ),
}

REASON_TO_LANGUAGE: dict[str, str] = {
    "RING_ON_TABLE_UNINSERTED": "REGRASP_RING_AND_INSERT_ONTO_PEG",
    "RING_ON_OR_AGAINST_BASE": "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG",
}

RECOVERY_LANGUAGE_CHOICES: dict[int, tuple[str, str]] = {
    1: ("RING_ON_TABLE_UNINSERTED", "REGRASP_RING_AND_INSERT_ONTO_PEG"),
    2: ("RING_ON_OR_AGAINST_BASE", "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG"),
}

RECOVERY_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "REGRASP_RING_AND_INSERT_ONTO_PEG": {
        "expectation": "RING_INSERTED_ON_PEG",
        "description": "The ring is inserted onto the peg and seated on the base.",
        "requires_sam2": True,
    },
    "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG": {
        "expectation": "RING_INSERTED_ON_PEG",
        "description": "The ring is inserted onto the peg and seated on the base.",
        "requires_sam2": True,
    },
}

FALLBACK_RECOVERY_EXPECTATION: dict[str, Any] = {
    "expectation": "RING_INSERTED_ON_PEG",
    "description": "The ring is inserted onto the peg and seated on the base.",
    "requires_sam2": True,
}

# Only override when VLM failed to detect a concrete failure, preserving VLM's
# distinction between open-table (1) vs on/against-base (2).
SAM2_MISALIGNED_OVERRIDE: dict[str, Any] = {
    "failure_reason_id": "RING_ON_OR_AGAINST_BASE",
    "recovery_language_id": "GRASP_RING_AVOID_BASE_AND_INSERT_ONTO_PEG",
    "only_if_no_failure": True,
    "evidence": (
        "SAM2 已检测到圆环未稳定套入柱子底座，而 VLM 未检出具体失败；按几何验证结果兜底判定为"
        "圆环位于底座上或紧贴底座且未套入柱子，需从远离底座一侧避障抓取并插入柱子。"
    ),
}

_RING_ON_PEG_WORKER = str(
    Path(__file__).resolve().parents[4] / "scripts" / "grounded_ring_on_peg_worker.py"
)

PLACEMENT_DEFAULTS: dict[str, Any] = {
    "relation": "ring_on_peg",
    "source_query": "blue ring",
    "target_query": "white vertical peg",
    "base_query": "white rectangular base",
    "worker_path": _RING_ON_PEG_WORKER,
    "prepare_interval_s": 1.0,
    "confirm_s": 3.0,
    "confirm_samples": 4,
    "box_threshold": 0.20,
    "text_threshold": 0.25,
    "ring_center_tolerance_px": 10.0,
    "ring_min_depth": 0.75,
    "ring_seat_tolerance_px": 0.0,
    "ring_max_seat_clearance_px": 60.0,
    "ring_max_width_scale": 2.0,
    "ring_max_area_scale": 3.0,
    "ring_track_max_center_jump_scale": 1.5,
    "ring_track_min_iou": 0.10,
    "ring_track_max_aspect_change": 1.75,
    "ring_reacquire_max_prev_distance_scale": 6.0,
    "ring_reacquire_max_peg_distance_scale": 4.0,
    "ring_min_blue_fraction": 0.20,
    "ring_stability_px": 8.0,
}

# Faster VLAC stall detection defaults for the ring-on-peg task.
# Explicit CLI flags (--vlac.*) always take precedence over these defaults.
VLAC_DEFAULTS: dict[str, Any] = {
    "startup_grace_s": 6.0,
    "stall_window_s": 8.0,
    "stall_min_samples": 5,
    "stall_confirm_s": 2.0,
    "value_trend_s": 1.5,
}
