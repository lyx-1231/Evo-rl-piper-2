"""Recovery-language labels shared by rollout collection and inference.

Legacy module-level constants remain exported for the default
``kettle_green_plate`` task profile to preserve backward compatibility.
"""

from __future__ import annotations

from lerobot.utils.task_profiles import (
    DEFAULT_TASK_PROFILE,
    TaskProfile,
    get_task_profile,
)

_DEFAULT_PROFILE = get_task_profile(DEFAULT_TASK_PROFILE)

RECOVERY_LANGUAGES = dict(_DEFAULT_PROFILE.recovery_languages)
REASON_TO_LANGUAGE = dict(_DEFAULT_PROFILE.reason_to_language)
RECOVERY_LANGUAGE_CHOICES = dict(_DEFAULT_PROFILE.language_choices)


def build_recovery_task(
    original_task: str,
    recovery_language_id: str,
    task_profile: str | TaskProfile | None = None,
) -> str:
    """Build the English task string stored on recovery frames."""
    profile = (
        task_profile
        if isinstance(task_profile, TaskProfile)
        else get_task_profile(task_profile)
    )
    return profile.build_recovery_task(original_task, recovery_language_id)
