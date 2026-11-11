import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from lerobot.scripts.recovery_vlm_monitor import RecoveryVLMConfig, RecoveryVLMMonitor, parse_vlm_json


def test_parse_vlm_json_validates_and_maps_shape():
    parsed = parse_vlm_json(
        '{"failure_detected":true,"failure_reason":"cup_slipped",'
        '"recovery_language_index":1,"confidence":0.87,"evidence":"杯子离开夹爪"}',
        option_count=4,
    )
    assert parsed["failure_detected"] is True
    assert parsed["failure_reason"] == "cup_slipped"
    assert parsed["recovery_language_index"] == 1
    assert parsed["confidence"] == 0.87


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"failure_detected":"yes","failure_reason":"cup_slipped",'
        '"recovery_language_index":1,"confidence":0.8}',
        '{"failure_detected":true,"failure_reason":"made_up",'
        '"recovery_language_index":1,"confidence":0.8}',
        '{"failure_detected":true,"failure_reason":"cup_slipped",'
        '"recovery_language_index":8,"confidence":0.8}',
        '{"failure_detected":false,"failure_reason":"none",'
        '"recovery_language_index":0,"confidence":0.8}',
    ],
)
def test_parse_vlm_json_rejects_invalid_output(text):
    with pytest.raises(ValueError):
        parse_vlm_json(text, option_count=4)


def test_monitor_samples_both_views_and_keeps_latest_pending_job(tmp_path):
    monitor = RecoveryVLMMonitor(
        RecoveryVLMConfig(enable=True, sample_interval_s=1),
        task="将杯子放入盒子",
        output_path=tmp_path / "events.jsonl",
    )
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    monitor.begin_episode(3)
    monitor.update({"head": frame, "wrist": frame}, now=1.0)
    frame[:] = 100
    monitor.update({"head": frame, "wrist": frame}, now=2.0)

    job = monitor._jobs.get_nowait()
    assert job["episode_index"] == 3
    assert job["sample_index"] == 1
    assert (job["previous"]["head"] == 0).all()
    assert (job["current"]["head"] == 100).all()
    assert (job["current"]["wrist"] == 100).all()
    assert monitor._jobs.empty()


def test_monitor_encodes_two_camera_pairs_and_validates_service_response(monkeypatch, tmp_path):
    monitor = RecoveryVLMMonitor(
        RecoveryVLMConfig(), task="cup task", output_path=tmp_path / "events.jsonl"
    )
    previous = np.zeros((8, 10, 3), dtype=np.uint8)
    current = np.full((8, 10, 3), 127, dtype=np.uint8)
    job = {
        "previous": {"head": previous, "wrist": previous},
        "current": {"head": current, "wrist": current},
    }
    returned = {
        "failure_detected": True,
        "failure_reason": "cup_slipped",
        "recovery_language_index": 1,
        "confidence": 0.91,
        "evidence": "杯子相对夹爪向下移动",
        "raw_response": "{model json}",
        "server_inference_s": 1.25,
    }
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(returned).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    result = monitor._infer(job)

    request = captured["request"]
    payload = json.loads(request.data)
    assert request.full_url == "http://127.0.0.1:8765/predict"
    assert captured["timeout"] == 90.0
    assert payload["camera_keys"] == ["head", "wrist"]
    assert payload["task"] == "cup task"
    for phase in ("previous", "current"):
        for key in ("head", "wrist"):
            image_bytes = base64.b64decode(payload["images"][phase][key])
            with Image.open(io.BytesIO(image_bytes)) as image:
                assert image.size == (10, 8)
    assert result["recovery_language_index"] == 1
    assert result["recovery_language"] == "重新抓取滑落的杯子，并确认夹持稳定"
    assert result["server_inference_s"] == 1.25


def test_monitor_writes_jsonl_events(tmp_path):
    monitor = RecoveryVLMMonitor(
        RecoveryVLMConfig(), task="cup task", output_path=tmp_path / "nested" / "events.jsonl"
    )
    monitor._emit({"event": "test", "text": "杯子滑落"})
    assert json.loads((tmp_path / "nested" / "events.jsonl").read_text()) == {
        "event": "test",
        "text": "杯子滑落",
    }


def test_recovery_vlm_config_rejects_invalid_options():
    with pytest.raises(ValueError, match="exactly two"):
        RecoveryVLMConfig(camera_keys=["head"])
    with pytest.raises(ValueError, match="at least two"):
        RecoveryVLMConfig(recovery_languages=["only one"])
    with pytest.raises(ValueError, match=r"http\(s\) URL"):
        RecoveryVLMConfig(service_url="not-a-url")
