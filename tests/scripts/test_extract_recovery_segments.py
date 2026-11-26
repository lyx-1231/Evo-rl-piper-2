import importlib.util
import sys
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "extract_recovery_segments.py"
SPEC = importlib.util.spec_from_file_location("extract_recovery_segments", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
recovery_segments = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = recovery_segments
SPEC.loader.exec_module(recovery_segments)


ORIGINAL_TASK = "Put the kettle in the center of the green plate."
GRASP_TASK_ID = "GRASP_KETTLE_FROM_ABOVE_AND_PLACE_ON_PLATE"
REGRASP_TASK_ID = "REGRASP_KETTLE_AND_CENTER_ON_PLATE"


def make_frame(
    *,
    index,
    episode_index,
    frame_index,
    manual=0,
    recovery_policy=0,
    recovery_success=-1,
    attempt_id=0,
    language="",
    task=ORIGINAL_TASK,
):
    return {
        "index": index,
        "episode_index": episode_index,
        "frame_index": frame_index,
        "task_index": 0,
        recovery_segments.INTERVENTION_FIELD: manual,
        recovery_segments.RECOVERY_FIELD: recovery_policy,
        recovery_segments.RECOVERY_SUCCESS_FIELD: recovery_success,
        recovery_segments.RECOVERY_ATTEMPT_FIELD: attempt_id,
        recovery_segments.RECOVERY_LANGUAGE_ID_FIELD: language,
        "_task": task,
    }


def task_names_for(frames):
    names = {}
    for frame in frames.to_dict(orient="records"):
        names[0] = frame["_task"]
    return names


def test_segments_are_split_by_manual_boundary_and_recovery_attempt_id():
    frames = pd.DataFrame(
        [
            make_frame(
                index=0,
                episode_index=0,
                frame_index=0,
                recovery_policy=1,
                recovery_success=1,
                attempt_id=1,
                language=GRASP_TASK_ID,
            ),
            make_frame(
                index=1,
                episode_index=0,
                frame_index=1,
                recovery_policy=1,
                recovery_success=1,
                attempt_id=1,
                language=GRASP_TASK_ID,
            ),
            make_frame(
                index=2,
                episode_index=0,
                frame_index=2,
                recovery_policy=1,
                recovery_success=1,
                attempt_id=2,
                language="",
            ),
            make_frame(index=3, episode_index=0, frame_index=3),
            make_frame(index=4, episode_index=0, frame_index=4, manual=1),
            make_frame(index=5, episode_index=0, frame_index=5, manual=1),
            make_frame(
                index=6,
                episode_index=1,
                frame_index=0,
                manual=1,
                language=REGRASP_TASK_ID,
            ),
            make_frame(
                index=7,
                episode_index=1,
                frame_index=1,
                recovery_policy=1,
                recovery_success=0,
                attempt_id=1,
                language=GRASP_TASK_ID,
            ),
        ]
    )

    segments = recovery_segments.prepare_segments(
        frames,
        task_names_for(frames),
        original_task=ORIGINAL_TASK,
        fallback_language=ORIGINAL_TASK,
    )

    assert [
        (
            segment.source_kind,
            segment.source_episode_index,
            segment.source_start_frame,
            segment.source_end_frame,
        )
        for segment in segments
    ] == [
        ("recovery_policy_success", 0, 0, 2),
        ("recovery_policy_success", 0, 2, 3),
        ("manual_intervention", 0, 4, 6),
        ("manual_intervention", 1, 0, 1),
    ]
    assert [segment.language_source for segment in segments] == [
        "source",
        "fallback",
        "fallback",
        "source",
    ]
    assert [segment.source_recovery_attempt_id for segment in segments[:2]] == [1, 2]
    assert segments[1].recovery_language_id == ORIGINAL_TASK
    assert segments[2].recovery_language_id == ORIGINAL_TASK
    assert segments[2].fallback_reason == "missing_recovery_language_id"


def test_gap_splits_manual_intervention_even_with_same_source_episode():
    frames = pd.DataFrame(
        [
            make_frame(
                index=0,
                episode_index=0,
                frame_index=0,
                manual=1,
                language=REGRASP_TASK_ID,
            ),
            make_frame(index=1, episode_index=0, frame_index=1),
            make_frame(
                index=2,
                episode_index=0,
                frame_index=2,
                manual=1,
                language=REGRASP_TASK_ID,
            ),
        ]
    )

    segments = recovery_segments.prepare_segments(
        frames,
        task_names_for(frames),
        original_task=ORIGINAL_TASK,
        fallback_language=ORIGINAL_TASK,
    )

    assert [(segment.source_start_frame, segment.source_end_frame) for segment in segments] == [
        (0, 1),
        (2, 3),
    ]


def test_conflicting_language_ids_use_fallback():
    frames = pd.DataFrame(
        [
            make_frame(
                index=0,
                episode_index=0,
                frame_index=0,
                manual=1,
                language=GRASP_TASK_ID,
            ),
            make_frame(
                index=1,
                episode_index=0,
                frame_index=1,
                manual=1,
                language=REGRASP_TASK_ID,
            ),
        ]
    )

    segments = recovery_segments.prepare_segments(
        frames,
        task_names_for(frames),
        original_task=ORIGINAL_TASK,
        fallback_language=ORIGINAL_TASK,
    )

    assert len(segments) == 1
    assert segments[0].recovery_language_id == ORIGINAL_TASK
    assert segments[0].fallback_reason == "conflicting_recovery_language_ids"


def test_markdown_report_records_output_episode_sequence():
    segment = recovery_segments.RecoverySegment(
        source_episode_index=7,
        source_start_frame=10,
        source_end_frame=12,
        source_indices=[100, 101],
        source_kind=recovery_segments.RECOVERY_SOURCE,
        source_recovery_attempt_id=2,
        source_recovery_language_ids=[GRASP_TASK_ID],
        source_task=ORIGINAL_TASK,
        original_task=ORIGINAL_TASK,
        recovery_language_id=GRASP_TASK_ID,
        recovery_language="Align the gripper above the kettle.",
        task="Recovery task",
        language_source="source",
    )
    manifest = {
        "source_root": "/source",
        "output_root": "/output",
        "output_episode_count": 1,
        "output_frame_count": 2,
        "manual_episode_indices": [],
        "recovery_policy_episode_indices": [0],
        "fallback_episode_indices": [],
        "segments": [recovery_segments.segment_manifest_entry(0, segment)],
    }

    report = recovery_segments.render_markdown_report(manifest)

    assert "| 0 | recovery_policy_success | 7 | [10, 12) | 2 |" in report
