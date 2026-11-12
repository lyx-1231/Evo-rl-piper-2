"""Fixed recovery-language labels shared by rollout collection and inference."""

from __future__ import annotations

RECOVERY_LANGUAGES = {
    "REGRASP_KETTLE_FROM_ABOVE": (
        "Move the gripper above the kettle, align it with the kettle, and grasp the kettle again."
    ),
    "UPRIGHT_KETTLE_THEN_REGRASP": "Upright the kettle first, then grasp the kettle again.",
    "REGRASP_KETTLE_AND_REPLACE_ON_PLATE": (
        "Regrasp the kettle, align it with the green plate, and place it at the center of the green plate."
    ),
}

REASON_TO_LANGUAGE = {
    "KETTLE_GRASP_FAILED": "REGRASP_KETTLE_FROM_ABOVE",
    "KETTLE_TIPPED_OVER": "UPRIGHT_KETTLE_THEN_REGRASP",
    "KETTLE_PLACEMENT_MISALIGNED": "REGRASP_KETTLE_AND_REPLACE_ON_PLATE",
}

RECOVERY_LANGUAGE_CHOICES = {
    1: ("KETTLE_GRASP_FAILED", "REGRASP_KETTLE_FROM_ABOVE"),
    2: ("KETTLE_TIPPED_OVER", "UPRIGHT_KETTLE_THEN_REGRASP"),
    3: ("KETTLE_PLACEMENT_MISALIGNED", "REGRASP_KETTLE_AND_REPLACE_ON_PLATE"),
}


def build_recovery_task(original_task: str, recovery_language_id: str) -> str:
    """Build the English task string stored on recovery frames."""
    recovery_language = RECOVERY_LANGUAGES[recovery_language_id]
    return f"Original task: {original_task} Recovery task: {recovery_language}"
