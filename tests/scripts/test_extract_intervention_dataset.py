import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "extract_intervention_dataset.py"
SPEC = importlib.util.spec_from_file_location("extract_intervention_dataset", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
extract_intervention_dataset = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = extract_intervention_dataset
SPEC.loader.exec_module(extract_intervention_dataset)


VIDEO_FEATURE = {
    "dtype": "video",
    "shape": (2, 3, 3),
    "names": ["height", "width", "channels"],
}


def test_select_video_frame_accepts_squeezed_single_frame():
    frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)

    selected = extract_intervention_dataset.select_video_frame(
        frame,
        batch_offset=0,
        batch_size=1,
        video_key="observation.images.head",
    )

    assert selected.shape == (2, 3, 3)
    assert np.array_equal(selected, frame)


def test_select_video_frame_accepts_unsqueezed_single_frame():
    frame = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(1, 2, 3, 3)

    selected = extract_intervention_dataset.select_video_frame(
        frame,
        batch_offset=0,
        batch_size=1,
        video_key="observation.images.head",
    )

    assert np.array_equal(selected, frame[0])


def test_select_video_frame_selects_from_multi_frame_batch():
    batch = np.arange(2 * 2 * 3 * 3, dtype=np.uint8).reshape(2, 2, 3, 3)

    selected = extract_intervention_dataset.select_video_frame(
        batch,
        batch_offset=1,
        batch_size=2,
        video_key="observation.images.wrist",
    )

    assert np.array_equal(selected, batch[1])


def test_select_video_frame_rejects_two_dimensional_frame():
    with pytest.raises(ValueError, match="Expected a frame batch"):
        extract_intervention_dataset.select_video_frame(
            np.zeros((2, 3), dtype=np.uint8),
            batch_offset=0,
            batch_size=1,
            video_key="observation.images.head",
        )


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((2, 3, 3), dtype=np.uint8),
        np.zeros((3, 2, 3), dtype=np.uint8),
    ],
)
def test_prepare_frame_value_returns_valid_hwc_frame(frame):
    prepared = extract_intervention_dataset.prepare_frame_value(frame, VIDEO_FEATURE)

    assert prepared.shape == (2, 3, 3)
    assert prepared.flags.c_contiguous


def test_prepare_frame_value_rejects_invalid_image_shape():
    with pytest.raises(ValueError, match="Cannot convert image frame"):
        extract_intervention_dataset.prepare_frame_value(
            np.zeros((3, 3, 3), dtype=np.uint8),
            VIDEO_FEATURE,
        )
