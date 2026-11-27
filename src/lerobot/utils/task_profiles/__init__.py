"""Task profile registry for multi-task human-in-loop intervention and recovery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lerobot.utils.task_profiles import insert_ring_onto_peg, kettle_green_plate

DEFAULT_TASK_PROFILE = kettle_green_plate.PROFILE_ID


@dataclass(frozen=True)
class TaskProfile:
    """Task-specific configuration for VLAC/SAM2 verification, VLM recovery, and labeling."""

    profile_id: str
    default_task: str
    failure_reasons: frozenset[str]
    recovery_languages: dict[str, str]
    reason_to_language: dict[str, str]
    language_choices: dict[int, tuple[str, str]]
    recovery_expectations: dict[str, dict[str, Any]]
    fallback_expectation: dict[str, Any]
    placement_defaults: dict[str, Any] = field(default_factory=dict)
    vlac_defaults: dict[str, Any] = field(default_factory=dict)
    sam2_misaligned_override: dict[str, str] | None = None

    @property
    def choice_keys(self) -> set[str]:
        return {str(choice) for choice in self.language_choices}

    def has_recovery_vocabulary(self) -> bool:
        return bool(self.recovery_languages and self.language_choices)

    def recovery_expectation(self, recovery_language_id: str | None) -> dict[str, Any]:
        if recovery_language_id in self.recovery_expectations:
            return dict(self.recovery_expectations[recovery_language_id])
        return dict(self.fallback_expectation)

    def build_recovery_task(self, original_task: str, recovery_language_id: str) -> str:
        recovery_language = self.recovery_languages[recovery_language_id]
        return f"Original task: {original_task} Recovery task: {recovery_language}"


TASK_PROFILES: dict[str, TaskProfile] = {
    kettle_green_plate.PROFILE_ID: TaskProfile(
        profile_id=kettle_green_plate.PROFILE_ID,
        default_task=kettle_green_plate.DEFAULT_TASK,
        failure_reasons=kettle_green_plate.FAILURE_REASONS,
        recovery_languages=dict(kettle_green_plate.RECOVERY_LANGUAGES),
        reason_to_language=dict(kettle_green_plate.REASON_TO_LANGUAGE),
        language_choices=dict(kettle_green_plate.RECOVERY_LANGUAGE_CHOICES),
        recovery_expectations={
            key: dict(value) for key, value in kettle_green_plate.RECOVERY_EXPECTATIONS.items()
        },
        fallback_expectation=dict(kettle_green_plate.FALLBACK_RECOVERY_EXPECTATION),
        placement_defaults=dict(kettle_green_plate.PLACEMENT_DEFAULTS),
        sam2_misaligned_override=dict(kettle_green_plate.SAM2_MISALIGNED_OVERRIDE),
    ),
    insert_ring_onto_peg.PROFILE_ID: TaskProfile(
        profile_id=insert_ring_onto_peg.PROFILE_ID,
        default_task=insert_ring_onto_peg.DEFAULT_TASK,
        failure_reasons=insert_ring_onto_peg.FAILURE_REASONS,
        recovery_languages=dict(insert_ring_onto_peg.RECOVERY_LANGUAGES),
        reason_to_language=dict(insert_ring_onto_peg.REASON_TO_LANGUAGE),
        language_choices=dict(insert_ring_onto_peg.RECOVERY_LANGUAGE_CHOICES),
        recovery_expectations={
            key: dict(value) for key, value in insert_ring_onto_peg.RECOVERY_EXPECTATIONS.items()
        },
        fallback_expectation=dict(insert_ring_onto_peg.FALLBACK_RECOVERY_EXPECTATION),
        placement_defaults=dict(insert_ring_onto_peg.PLACEMENT_DEFAULTS),
        vlac_defaults=dict(insert_ring_onto_peg.VLAC_DEFAULTS),
        sam2_misaligned_override=(
            dict(insert_ring_onto_peg.SAM2_MISALIGNED_OVERRIDE)
            if insert_ring_onto_peg.SAM2_MISALIGNED_OVERRIDE is not None
            else None
        ),
    ),
}


def list_task_profiles() -> tuple[str, ...]:
    return tuple(TASK_PROFILES.keys())


def get_task_profile(profile_id: str | None = None) -> TaskProfile:
    resolved = DEFAULT_TASK_PROFILE if profile_id is None else str(profile_id).strip()
    if resolved not in TASK_PROFILES:
        available = ", ".join(sorted(TASK_PROFILES))
        raise ValueError(f"Unknown task_profile {profile_id!r}. Available profiles: {available}.")
    return TASK_PROFILES[resolved]


def apply_task_profile_to_placement_config(
    placement_config: Any,
    profile: TaskProfile,
    *,
    default_config: Any,
) -> None:
    """Fill task-profile SAM2 defaults without overriding explicit CLI values."""
    for field_name, profile_value in profile.placement_defaults.items():
        if not hasattr(placement_config, field_name) or not hasattr(default_config, field_name):
            continue
        if getattr(placement_config, field_name) == getattr(default_config, field_name):
            setattr(placement_config, field_name, profile_value)


def apply_task_profile_to_vlac_config(
    vlac_config: Any,
    profile: TaskProfile,
    *,
    default_config: Any,
) -> None:
    """Fill task-profile VLAC defaults without overriding explicit CLI values."""
    for field_name, profile_value in profile.vlac_defaults.items():
        if not hasattr(vlac_config, field_name) or not hasattr(default_config, field_name):
            continue
        if getattr(vlac_config, field_name) == getattr(default_config, field_name):
            setattr(vlac_config, field_name, profile_value)
