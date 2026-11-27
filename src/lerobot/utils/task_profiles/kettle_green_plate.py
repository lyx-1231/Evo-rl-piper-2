"""Kettle-on-green-plate task profile (default, backward-compatible)."""

from __future__ import annotations

from typing import Any

PROFILE_ID = "kettle_green_plate"
DEFAULT_TASK = "Put the kettle in the center of the green plate."

FAILURE_REASONS = frozenset(
    {
        "KETTLE_GRASP_FAILED",
        "KETTLE_TIPPED_OVER",
        "KETTLE_PLACEMENT_MISALIGNED",
        "NO_CLEAR_FAILURE",
        "UNCERTAIN_FAILURE",
    }
)

RECOVERY_LANGUAGES = {
    "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE": (
        "Align the gripper above the kettle, grasp the kettle, and place it at the center of the green plate."
    ),
    "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE": (
        "Upright the kettle, grasp the kettle, and place it at the center of the green plate."
    ),
    "REGRASP_KETTLE_AND_CENTER_ON_PLATE": (
        "Regrasp the kettle and place it at the center of the green plate."
    ),
}

REASON_TO_LANGUAGE = {
    "KETTLE_GRASP_FAILED": "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE",
    "KETTLE_TIPPED_OVER": "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE",
    "KETTLE_PLACEMENT_MISALIGNED": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
}

RECOVERY_LANGUAGE_CHOICES = {
    1: ("KETTLE_GRASP_FAILED", "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"),
    2: ("KETTLE_TIPPED_OVER", "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE"),
    3: ("KETTLE_PLACEMENT_MISALIGNED", "REGRASP_KETTLE_AND_CENTER_ON_PLATE"),
}

RECOVERY_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE": {
        "expectation": "KETTLE_ON_PLATE",
        "description": "The kettle is placed on the green plate.",
        "requires_sam2": False,
    },
    "UPRIGHT_KETTLE_THEN_GRASP_AND_PLACE": {
        "expectation": "KETTLE_UPRIGHT",
        "description": "The kettle is upright and is not tipped over.",
        "requires_sam2": False,
    },
    "REGRASP_KETTLE_AND_CENTER_ON_PLATE": {
        "expectation": "KETTLE_PLACED_AND_CENTERED",
        "description": "The kettle is placed at the center of the green plate.",
        "requires_sam2": True,
    },
}

FALLBACK_RECOVERY_EXPECTATION: dict[str, Any] = {
    "expectation": "KETTLE_PLACED_AND_CENTERED",
    "description": "The kettle is placed at the center of the green plate.",
    "requires_sam2": True,
}

SAM2_MISALIGNED_OVERRIDE: dict[str, str] = {
    "failure_reason_id": "KETTLE_PLACEMENT_MISALIGNED",
    "recovery_language_id": "REGRASP_KETTLE_AND_CENTER_ON_PLATE",
    "evidence": (
        "SAM2 已检测到水壶放置偏移超过允许范围；按放置几何验证结果判定为水壶未放在绿色盘子中心，"
        "需要重新抓取并放回绿色盘子中心。"
    ),
}

PLACEMENT_DEFAULTS: dict[str, Any] = {
    "relation": "center_distance",
    "source_query": "kettle",
    "target_query": "green plate",
    "center_distance_threshold_px": 12.0,
    "worker_path": "",
}
