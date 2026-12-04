import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "visualize_head_label_segments.py"
SPEC = importlib.util.spec_from_file_location("visualize_head_label_segments", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
labels = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = labels
SPEC.loader.exec_module(labels)


def classify(**overrides):
    values = {
        "is_intervention": 0.0,
        "is_recoverypolicy": 0.0,
        "attempt_id": 0,
        "recovery_success": -1,
        "collector_policy_id": "pretrained_model",
        "recovery_language_id": "",
        "recovery_language": "",
        "state": 0.0,
    }
    values.update(overrides)
    return labels.classify_frame(**values)


def test_classifies_three_primary_action_sources():
    original = classify()
    grasp = classify(
        is_recoverypolicy=1.0,
        attempt_id=1,
        recovery_success=-1,
        collector_policy_id="grasp_recovery",
        recovery_language_id="grasp_recovery:approach",
    )
    human = classify(is_intervention=1.0, collector_policy_id="human")

    assert original.category.key == "original"
    assert grasp.category.key == "grasp"
    assert human.category.key == "human"
    assert not original.issues
    assert not grasp.issues
    assert not human.issues


def test_successful_recovery_postprocessed_positive_is_not_called_manual():
    frame = classify(
        is_intervention=1.0,
        is_recoverypolicy=1.0,
        attempt_id=1,
        recovery_success=1,
        collector_policy_id="grasp_recovery",
        recovery_language_id="grasp_recovery:lift",
    )

    assert frame.category.key == "grasp"
    assert any("post-processing" in issue for issue in frame.issues)


def test_recovery_hold_is_not_called_original_policy():
    frame = classify(state=1.0, recovery_language_id="grasp_recovery:analyze")
    assert frame.category.key == "hold"


def test_conflicting_source_labels_are_flagged():
    frame = classify(
        is_recoverypolicy=1.0,
        attempt_id=1,
        recovery_success=0,
        is_intervention=1.0,
        collector_policy_id="grasp_recovery",
    )
    assert frame.category.key == "conflict"
    assert frame.issues


def test_segments_use_contiguous_dataset_frames_and_metadata_boundaries():
    frame_labels = [
        classify(),
        classify(),
        classify(
            is_recoverypolicy=1.0,
            attempt_id=1,
            recovery_success=0,
            collector_policy_id="grasp_recovery",
        ),
        classify(is_intervention=1.0, collector_policy_id="human"),
    ]
    episode = labels.EpisodeLabels(
        episode_index=2,
        frame_index=np.arange(4, dtype=np.int64),
        timestamp=np.arange(4, dtype=np.float64) / 30,
        labels=frame_labels,
    )

    segments = labels.build_segments(episode, fps=30)
    assert [
        (segment.start_frame, segment.end_frame_exclusive, segment.labels.category.key)
        for segment in segments
    ] == [
        (0, 2, "original"),
        (2, 3, "grasp"),
        (3, 4, "human"),
    ]


def test_reads_lerobot_v21_episode_metadata_and_paths():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        meta = root / "meta"
        meta.mkdir()
        (meta / "episodes.jsonl").write_text(
            "\n".join(
                json.dumps({"episode_index": index, "length": 10})
                for index in (2, 0, 1)
            )
            + "\n",
            encoding="utf-8",
        )
        info = {
            "codebase_version": "v2.1",
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": (
                "videos/chunk-{episode_chunk:03d}/{video_key}/"
                "episode_{episode_index:06d}.mp4"
            ),
        }

        layout, rows = labels.load_episode_rows(root, info)

        assert layout == "v2.1"
        assert [row["episode_index"] for row in rows] == [0, 1, 2]
        assert labels.data_path_for_v21_episode(
            root=root, info=info, episode_index=0
        ).as_posix().endswith(
            "data/chunk-000/episode_000000.parquet"
        )
