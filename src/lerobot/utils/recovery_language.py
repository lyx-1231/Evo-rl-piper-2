"""Fixed recovery-language labels shared by rollout collection and inference."""

from __future__ import annotations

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


def build_recovery_task(original_task: str, recovery_language_id: str) -> str:
    """Build the English task string stored on recovery frames."""
    recovery_language = RECOVERY_LANGUAGES[recovery_language_id]
    return f"Original task: {original_task} Recovery task: {recovery_language}"
