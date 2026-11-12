"""Standalone benchmark contracts; no model weights, torch or robot needed."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import qwen_single_image_benchmark as benchmark


class SingleImageBenchmarkTests(unittest.TestCase):
    def response(self, reason="KETTLE_GRASP_FAILED", language="REGRASP_KETTLE_FROM_ABOVE"):
        return {
            "objects": [{"name": "水壶", "location": "左侧桌面", "state": "直立"}],
            "spatial_relations": ["夹爪与水壶分离"],
            "failure_detected": reason in benchmark.REASON_TO_LANGUAGE,
            "failure_reason_id": reason, "recovery_language_id": language,
            "confidence": 0.8, "evidence": "用户说明抓取已经尝试，当前水壶仍在桌面。",
        }

    def test_every_fixed_mapping_uses_exact_service_language(self):
        for reason, language in benchmark.REASON_TO_LANGUAGE.items():
            with self.subTest(reason=reason):
                result = benchmark.parse_result(json.dumps(self.response(reason, language)))
                self.assertEqual(result["recovery_language"], benchmark.RECOVERY_LANGUAGES[language])
                self.assertEqual(result["objects"][0]["name"], "水壶")

    def test_uncertainty_and_normal_have_no_instruction(self):
        for reason in ("UNCERTAIN_FAILURE", "NO_CLEAR_FAILURE"):
            result = benchmark.parse_result(json.dumps(self.response(reason, None)))
            self.assertIsNone(result["recovery_language"])
            self.assertFalse(result["failure_detected"])

    def test_rejects_wrong_language_mapping(self):
        with self.assertRaisesRegex(ValueError, "mapping"):
            benchmark.parse_result(json.dumps(self.response(language="UPRIGHT_KETTLE_THEN_REGRASP")))

    def test_rejects_truncated_and_invalid_observations(self):
        with self.assertRaises(ValueError):
            benchmark.parse_result('{"objects": [')
        value = self.response()
        value["objects"] = [{"name": "水壶"}]
        with self.assertRaisesRegex(ValueError, "objects"):
            benchmark.parse_result(json.dumps(value))

    def test_fenced_json_is_accepted(self):
        result = benchmark.parse_result("```json\n" + json.dumps(self.response()) + "\n```")
        self.assertEqual(result["failure_reason_id"], "KETTLE_GRASP_FAILED")

    def test_prompt_contains_explicit_single_image_boundary_rules(self):
        prompt = benchmark.build_prompt(
            "Put the kettle in the center of the green plate.",
            "sam2_placement_misaligned",
            "",
        )
        self.assertIn("倒置（底朝上）、侧倒或横躺", prompt)
        self.assertIn("没有任何部位放置在绿色盘子上", prompt)
        self.assertIn("只要当前图像确认水壶至少有一部分已经放在绿色盘子上", prompt)
        self.assertIn("SAM2 触发信息是辅助证据，不是选择本类的额外前提", prompt)
        self.assertIn("即使同时还有一部分接触桌面", prompt)
        self.assertIn("只有确认水壶没有任何部位在盘子上，才按第 2 类", prompt)
        self.assertIn("明确看到水壶直立且已经居中放在绿色盘子上", prompt)
        self.assertIn("不能因为水壶看起来稳定", prompt)
        self.assertNotIn("稳定夹起、离开桌面正在正常搬运", prompt)

    def test_dry_run_saves_single_image_metadata_without_model(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "head.png"
            output = Path(directory) / "report.json"
            Image.new("RGB", (800, 600)).save(image)
            argv = ["benchmark", "--image", str(image), "--output", str(output), "--dry-run"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(benchmark.main(), 0)
            report = json.loads(output.read_text())
            self.assertEqual(report["original_size"], [800, 600])
            self.assertEqual(report["input_image_size"], [640, 480])
            self.assertEqual(report["trigger"], "none")
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["runs"], [])


if __name__ == "__main__":
    unittest.main()
