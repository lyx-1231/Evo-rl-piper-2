"""Autonomous SAM2 + GraspGenX + Pinocchio IK grasp recovery for Evo-RL rollouts.

Architecture:
- Perception + GraspGenX + Pinocchio IK run in a persistent headless worker subprocess
  inside the `piper_mujoco` conda environment (zero direct camera/CAN ownership).
- Evo-RL's `record_loop` owns the Orbbec RGB-D cameras and PiPER follower/leader arms,
  replays the planned joint-space trajectories frame-by-frame via `PolicySyncDualArmExecutor`
  (so the leader arm always mirrors the follower arm), and records every frame with
  accurate `complementary_info.*` annotations.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import select
import subprocess
import sys
import tempfile
import termios
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.utils.piper_sdk import PIPER_ACTION_KEYS, PIPER_JOINT_ACTION_KEYS

LOGGER = logging.getLogger(__name__)

# Default preset graspable objects per task keyword (case-insensitive substring match).
DEFAULT_TASK_OBJECT_PRESETS: tuple[tuple[tuple[str, ...], list[str]], ...] = (
    (("apple", "cup"), ["apple", "cup"]),
    (("kettle",), ["kettle"]),
    (("ring", "peg"), ["blue ring"]),
    (("ring",), ["blue ring"]),
    (("apple",), ["apple"]),
    (("cup",), ["cup"]),
)


def resolve_recovery_mode(
    configured_mode: str,
    task_profile_id: str | None = None,
    task: str | None = None,
) -> str:
    """Resolve effective grasp recovery mode: 'place_reset' or 'grasp_lift'."""
    if configured_mode in {"place_reset", "grasp_lift"}:
        return configured_mode
    profile_lower = (task_profile_id or "").lower()
    task_lower = (task or "").lower()
    if "insert_ring" in profile_lower or ("ring" in task_lower and "peg" in task_lower):
        return "grasp_lift"
    return "place_reset"


# Semantic target -> detector query overrides (e.g., kettle is recognized as "cup").
DEFAULT_DETECTOR_QUERY_MAP: dict[str, str] = {
    "kettle": "cup",
}


def resolve_detector_query(target_object: str, explicit_query: str | None = None) -> str:
    """Map semantic object name (e.g. 'kettle') to detector prompt (e.g. 'cup')."""
    if explicit_query and explicit_query.strip():
        return explicit_query.strip()
    key = target_object.strip().lower()
    return DEFAULT_DETECTOR_QUERY_MAP.get(key, target_object.strip())


def infer_candidate_objects(task: str | None, explicit_objects: list[str] | None = None) -> list[str]:
    """Resolve preset graspable objects from explicit config or task description."""
    if explicit_objects:
        cleaned = [str(item).strip() for item in explicit_objects if str(item).strip()]
        if cleaned:
            return cleaned
    task_lower = (task or "").lower()
    for keywords, objects in DEFAULT_TASK_OBJECT_PRESETS:
        if all(kw in task_lower for kw in keywords):
            return list(objects)
    return ["object"]


@dataclass
class GraspRecoveryConfig:
    """CLI configuration for `--grasp_recovery.*` in `lerobot-human-inloop-record`."""

    enable: bool = False
    # Recovery execution mode:
    # - "auto": kettle_green_plate -> "place_reset", insert_ring_onto_peg -> "grasp_lift"
    # - "place_reset": grasp -> place 20cm in front of base -> release -> retreat q_obs -> VLM verify
    # - "grasp_lift": grasp -> lift by `lift_height_m` (keep holding, no release) -> VLM verify
    mode: str = "auto"
    # Optional vertical lift height (metres) after grasping.
    # Defaults to 0.05m in `grasp_lift` mode, or uses real_piper_head.yaml's lift_height in `place_reset`.
    lift_height_m: float | None = None
    # Optional vertical Z offset (metres) applied to the final grasp TCP pose (negative = lower).
    # Defaults to -0.005m (5 mm lower, clamped safely >= z_table) in `grasp_lift` mode for thin rings; 0.0 in `place_reset`.
    grasp_z_offset_m: float | None = None
    # Which detector sources may auto-trigger grasp_recovery:
    # - "vlac" (default): only VLAC stall/progress events auto-trigger; SAM2 placement_misaligned prompts human ('i').
    # - "none": never auto-trigger; operator manually presses 'b' for grasp_recovery or 'i' for human takeover.
    # - "all": both VLAC and SAM2 placement events auto-trigger.
    auto_trigger_sources: str = "vlac"
    # "auto": VLM autonomously decides GRASP_RECOVERY / RETURN_TO_POLICY.
    # "manual": VLM diagnoses first, then operator reviews and decides whether/how to intervene.
    review_mode: str = "auto"
    # VLM diagnosis backend (reuses DeepSeek API or existing local Qwen HTTP service).
    vlm_provider: str = "deepseek"
    vlm_service_url: str = "http://127.0.0.1:8765/predict"
    vlm_base_url: str = "https://api.deepseek.com/v1"
    vlm_model: str = "deepseek-chat"
    vlm_api_key: str = field(default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY", ""))
    vlm_timeout_s: float = 45.0
    # Optional preset graspable object names; auto-inferred from task if empty.
    candidate_objects: list[str] = field(default_factory=list)
    # Cross-env worker pointing to Piper_Mujoco_Sim (conda env: piper_mujoco).
    python_executable: str = "/home/zhiyu/miniconda3/envs/piper_mujoco/bin/python"
    repo_dir: str = "/home/zhiyu/project/Piper_Mujoco_Sim"
    config_yaml: str = "real_piper_head.yaml"
    detector: str = "qwen3vl"
    planner: str = "graspgenx"
    use_wrist: bool = True
    head_camera_key: str = "head"
    wrist_camera_key: str = "wrist"
    # Target placement position [x, y, z] in PiPER base frame (metres): 25 cm in front of base.
    handover_pos: list[float] = field(default_factory=lambda: [0.25, 0.0, 0.06])
    # Optional override for detector text query (kettle defaults to "cup" automatically).
    detector_query_override: str = ""
    retreat_before_diagnose: bool = True
    segment_duration_s: float = 2.0
    settle_s: float = 0.35
    max_attempts_per_episode: int = 1
    # Anti-flipover grasp verification thresholds on PiPER `gripper.pos` (millimetres, 0..70).
    grasp_verify_min_width_mm: float = 4.0
    grasp_verify_max_width_mm: float = 68.0
    post_handover_cooldown_s: float = 10.0
    startup_timeout_s: float = 180.0
    request_timeout_s: float = 60.0
    collector_policy_id: str = "grasp_policy"
    hold_collector_policy_id: str = "recovery_hold"

    def __post_init__(self) -> None:
        if self.mode not in {"auto", "place_reset", "grasp_lift"}:
            raise ValueError("grasp_recovery.mode must be 'auto', 'place_reset', or 'grasp_lift'.")
        if self.lift_height_m is not None and (
            not np.isfinite(self.lift_height_m) or self.lift_height_m <= 0
        ):
            raise ValueError("grasp_recovery.lift_height_m must be positive and finite when provided.")
        if self.grasp_z_offset_m is not None and (
            not np.isfinite(self.grasp_z_offset_m) or not -0.03 <= self.grasp_z_offset_m <= 0.03
        ):
            raise ValueError("grasp_recovery.grasp_z_offset_m must be finite and within [-0.03, 0.03] metres.")
        if self.review_mode not in {"auto", "manual"}:
            raise ValueError("grasp_recovery.review_mode must be 'auto' or 'manual'.")
        if self.auto_trigger_sources not in {"vlac", "none", "all"}:
            raise ValueError("grasp_recovery.auto_trigger_sources must be 'vlac', 'none', or 'all'.")
        if self.vlm_provider not in {"deepseek", "qwen"}:
            raise ValueError("grasp_recovery.vlm_provider must be 'deepseek' or 'qwen'.")
        if self.detector not in {"qwen3vl", "yolo"}:
            raise ValueError("grasp_recovery.detector must be 'qwen3vl' or 'yolo'.")
        if self.planner not in {"graspgenx", "graspnet"}:
            raise ValueError("grasp_recovery.planner must be 'graspgenx' or 'graspnet'.")
        if len(self.handover_pos) != 3 or not all(np.isfinite(v) for v in self.handover_pos):
            raise ValueError("grasp_recovery.handover_pos must be 3 finite floats [x, y, z].")
        if self.segment_duration_s <= 0 or not np.isfinite(self.segment_duration_s):
            raise ValueError("grasp_recovery.segment_duration_s must be positive and finite.")
        if self.settle_s < 0 or not np.isfinite(self.settle_s):
            raise ValueError("grasp_recovery.settle_s must be non-negative and finite.")
        if self.max_attempts_per_episode < 1:
            raise ValueError("grasp_recovery.max_attempts_per_episode must be >= 1.")


def _quintic_scale(tau: float) -> float:
    tau = float(np.clip(tau, 0.0, 1.0))
    return 10.0 * (tau**3) - 15.0 * (tau**4) + 6.0 * (tau**5)


def obs_to_q_rad(obs: dict[str, Any]) -> np.ndarray:
    """Read PiPER 6-DoF joint positions from Evo-RL observation (degrees -> radians)."""
    deg = [float(obs[key]) for key in PIPER_JOINT_ACTION_KEYS]
    return np.deg2rad(np.asarray(deg, dtype=np.float64))


def obs_gripper_mm(obs: dict[str, Any]) -> float:
    """Read PiPER gripper opening from Evo-RL observation (millimetres, 0..70)."""
    return float(obs.get("gripper.pos", 0.0))


def q_rad_and_gripper_m_to_action(
    q_rad: np.ndarray,
    gripper_width_m: float,
    *,
    joint_lower: np.ndarray | None = None,
    joint_upper: np.ndarray | None = None,
    gripper_range_m: tuple[float, float] = (0.0, 0.07),
) -> dict[str, float]:
    """Convert Piper_Mujoco_Sim units (rad, metres) to Evo-RL PiperFollower units (deg, mm)."""
    q = np.asarray(q_rad, dtype=np.float64).reshape(6)
    if joint_lower is not None and joint_upper is not None:
        q = np.clip(q, joint_lower, joint_upper)
    q_deg = np.rad2deg(q)
    w_m = float(np.clip(gripper_width_m, gripper_range_m[0], gripper_range_m[1]))
    action = {key: float(val) for key, val in zip(PIPER_JOINT_ACTION_KEYS, q_deg, strict=True)}
    action["gripper.pos"] = w_m * 1000.0
    return action


def build_quintic_trajectory(
    q_start_rad: np.ndarray,
    q_goal_rad: np.ndarray,
    gripper_start_m: float,
    gripper_goal_m: float,
    *,
    duration_s: float,
    fps: int,
    stage: str,
    joint_lower: np.ndarray | None = None,
    joint_upper: np.ndarray | None = None,
    gripper_range_m: tuple[float, float] = (0.0, 0.07),
) -> list[tuple[str, dict[str, float]]]:
    """Generate per-frame quintic joint-space actions at `fps`."""
    q0 = np.asarray(q_start_rad, dtype=np.float64).reshape(6)
    q1 = np.asarray(q_goal_rad, dtype=np.float64).reshape(6)
    steps = max(int(round(max(duration_s, 0.05) * fps)), 1)
    out: list[tuple[str, dict[str, float]]] = []
    for idx in range(1, steps + 1):
        s = _quintic_scale(idx / steps)
        q_cmd = q0 + s * (q1 - q0)
        g_cmd = gripper_start_m + s * (gripper_goal_m - gripper_start_m)
        out.append(
            (
                stage,
                q_rad_and_gripper_m_to_action(
                    q_cmd,
                    g_cmd,
                    joint_lower=joint_lower,
                    joint_upper=joint_upper,
                    gripper_range_m=gripper_range_m,
                ),
            )
        )
    return out


def build_hold_trajectory(
    q_rad: np.ndarray,
    gripper_width_m: float,
    *,
    duration_s: float,
    fps: int,
    stage: str,
    joint_lower: np.ndarray | None = None,
    joint_upper: np.ndarray | None = None,
    gripper_range_m: tuple[float, float] = (0.0, 0.07),
) -> list[tuple[str, dict[str, float]]]:
    steps = max(int(round(max(duration_s, 0.0) * fps)), 0)
    if steps == 0:
        return []
    act = q_rad_and_gripper_m_to_action(
        q_rad,
        gripper_width_m,
        joint_lower=joint_lower,
        joint_upper=joint_upper,
        gripper_range_m=gripper_range_m,
    )
    return [(stage, dict(act)) for _ in range(steps)]


def extract_orbbec_rgbd(robot: Any, camera_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract latest aligned `(color_bgr, depth_m)` from Evo-RL's OrbbecRGBDCamera."""
    cameras = getattr(robot, "cameras", {})
    cam = cameras.get(camera_key)
    if cam is None:
        raise RuntimeError(f"Camera {camera_key!r} is not attached to robot.")
    sample = getattr(cam, "consumed", None) or getattr(cam, "latest", None)
    if not isinstance(sample, dict) or "color" not in sample or "depth" not in sample:
        raise RuntimeError(
            f"Camera {camera_key!r} has no RGB-D sample. Ensure `--depth.enable=true` "
            f"and `{camera_key}` is included in `--depth.cameras`."
        )
    color = np.asarray(sample["color"], dtype=np.uint8)
    # Evo-RL cameras default to RGB; Piper_Mujoco_Sim expects BGR.
    color_mode = getattr(getattr(cam, "config", None), "color_mode", "rgb")
    if getattr(color_mode, "value", color_mode) == "rgb":
        color_bgr = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
    else:
        color_bgr = color.copy()
    depth_u16 = np.asarray(sample["depth"], dtype=np.uint16)
    scale_mm = float(sample.get("metadata", {}).get("depth_scale_mm", 1.0))
    depth_m = depth_u16.astype(np.float32) * (scale_mm * 1e-3)
    return color_bgr, depth_m


class GraspDiagnosisVLM:
    """Diagnoses unobstructed head image via existing DeepSeek API or local Qwen service."""

    def __init__(self, config: GraspRecoveryConfig, task: str | None) -> None:
        self.config = config
        self.task = task or ""

    def _encode_jpeg_b64(self, image_rgb: np.ndarray) -> str:
        bgr = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode head frame for VLM diagnosis.")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @staticmethod
    def _as_bool(val: Any, default: bool = False) -> bool:
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            s = val.strip().lower()
            if s in {"true", "1", "yes"}:
                return True
            if s in {"false", "0", "no"}:
                return False
            return default
        if isinstance(val, (int, float)):
            return bool(val)
        return default

    def _build_prompt(self, candidate_objects: list[str], mode: str = "place_reset") -> str:
        obj_list = ", ".join(f'"{o}"' for o in candidate_objects)
        default_obj = candidate_objects[0] if candidate_objects else "target"
        if mode == "grasp_lift":
            return (
                "You are a robotic manipulation failure diagnosis router.\n"
                f"Current task: {self.task}\n"
                f"Allowed graspable target objects: [{obj_list}]\n"
                "Inspect the camera image step-by-step before deciding:\n"
                "1. Check if the robot gripper fingers are currently clamping/holding the target object lifted off the table (`object_in_gripper=true`) or empty/separated from it (`object_in_gripper=false`).\n"
                "2. Choose `GRASP_RECOVERY` ONLY when `object_in_gripper=false` AND a target object from the allowed list is lying on the table and needs to be grasped and lifted.\n"
                "3. Choose `RETURN_TO_POLICY` if `object_in_gripper=true` or grasping is not needed.\n"
                "If decision is `GRASP_RECOVERY`, set `target_object` to one exact string from the allowed list; otherwise set `target_object` to null.\n"
                "Respond with ONLY a single valid JSON object (write `reason` FIRST before deciding):\n"
                '{"reason": "step-by-step visual check", "object_in_gripper": false, "tipped_over": false, "decision": "GRASP_RECOVERY", "target_object": '
                f'"{default_obj}"'
                "}"
            )
        kettle_plate_hint = ""
        if "kettle" in self.task.lower() and "plate" in self.task.lower():
            kettle_plate_hint = (
                "Visual appearance guide:\n"
                "- `kettle`: a tall light-green cylindrical mug/kettle with a tan curved handle, a short tan spout, and a circular open top mouth.\n"
                "- `green plate`: a flat round light-green saucer/coaster on the white tabletop.\n"
                "- CRITICAL same-color occlusion rule: Because both the kettle and the plate are light-green, when the kettle is ALREADY sitting on (or overlapping) the green plate, "
                "its base covers most of the plate (looking like a single green mug on a coaster, with NO second separate empty green plate anywhere else on the white table). "
                "In that case `separate_empty_plate_visible=false` and `on_or_touching_plate=true` -> you MUST output `RETURN_TO_POLICY`!\n"
            )
        return (
            "You are a robotic manipulation failure diagnosis router.\n"
            f"Current task: {self.task}\n"
            f"Allowed graspable target objects: [{obj_list}]\n"
            f"{kettle_plate_hint}"
            "Inspect the camera image carefully through FOUR mandatory checks in `reason` BEFORE choosing `decision`:\n"
            "Check 1 (`object_in_gripper`): Look closely at BOTH the kettle's circular top opening/rim AND the black robot base at the top-center edge of the white table:\n"
            "  - Set `object_in_gripper=true` if a black gripper finger/jaw is inserted inside, clamping, or touching the top circular rim/opening of the object, OR if the object is lifted/hovering above the table (casting a blurry detached shadow below it) while the robot arm is rotated away from its parked top-center pose.\n"
            "  - Set `object_in_gripper=false` ONLY if the object's circular top opening/rim is 100% clean and unobstructed by any black finger AND the object is resting directly on the tabletop.\n"
            "Check 2 (`tipped_over`): Is the target object lying horizontally on its side on the table (`tipped_over=true`), or standing upright with its circular opening facing upward (`tipped_over=false`)?\n"
            "Check 3 (`separate_empty_plate_visible`): Count the separate light-green items on the white tabletop:\n"
            "  - Set `separate_empty_plate_visible=true` ONLY if you clearly see TWO completely separate green items separated by white tabletop: (1) the upright kettle AND (2) a completely EMPTY, uncovered flat round green plate sitting elsewhere on the white table.\n"
            "  - Set `separate_empty_plate_visible=false` if there is only ONE green object/cluster on the white table (i.e. the kettle is already resting on or partially covering the green plate/coaster, with NO separate uncovered round green plate elsewhere).\n"
            "Check 4 (`on_or_touching_plate`): Is the target object's base already sitting on, overlapping, or touching the green plate/coaster (`on_or_touching_plate=true`), or completely separated from the empty green plate by white tabletop (`on_or_touching_plate=false`)?\n\n"
            "Decision rule:\n"
            "- Choose `GRASP_RECOVERY` ONLY when ALL FOUR conditions hold simultaneously: "
            "`object_in_gripper=false` AND `tipped_over=false` AND `separate_empty_plate_visible=true` AND `on_or_touching_plate=false`.\n"
            "- Choose `RETURN_TO_POLICY` if ANY check violates this (`object_in_gripper=true` OR `tipped_over=true` OR `separate_empty_plate_visible=false` OR `on_or_touching_plate=true`).\n"
            "Respond with ONLY a single valid JSON object (keep `reason` concise, <=35 words; write `reason` and the 4 boolean fields FIRST, then set `decision` and `target_object`; use JSON `true`/`false`/`null`):\n"
            "- Format when ALL 4 checks pass:\n"
            '{"reason": "1) top rim & arm: ...; 2) upright: ...; 3) two separate green items: ...; 4) on_plate: ...", '
            '"object_in_gripper": false, "tipped_over": false, "separate_empty_plate_visible": true, "on_or_touching_plate": false, '
            f'"decision": "GRASP_RECOVERY", "target_object": "{default_obj}"'
            "}\n"
            "- Format when ANY check fails:\n"
            '{"reason": "1) top rim & arm: ...; 2) upright: ...; 3) two separate green items: ...; 4) on_plate: ...", '
            '"object_in_gripper": false, "tipped_over": false, "separate_empty_plate_visible": false, "on_or_touching_plate": true, '
            '"decision": "RETURN_TO_POLICY", "target_object": null}'
        )

    def _build_verify_prompt(self, target_object: str, has_before_image: bool = False) -> str:
        if has_before_image:
            image_intro = (
                "You are given TWO unobstructed third-person (head) camera images:\n"
                "- Image 1 (BEFORE): captured right before grasp recovery started.\n"
                "- Image 2 (AFTER): captured after grasp recovery relocated the object and retreated.\n"
            )
        else:
            image_intro = (
                "You are given the unobstructed third-person (head) camera image (AFTER) captured after grasp recovery.\n"
            )
        return (
            "You are a robotic manipulation recovery verification judge.\n"
            f"Current task: {self.task}\n"
            f"{image_intro}"
            "Focus ONLY on the 2D tabletop position of the target object (do NOT judge tilt or orientation).\n"
            "Judge strictly using these two rules:\n"
            f"- `completed`: true if in the AFTER image the {target_object} is located in the general reachable area "
            "in front of the robot arm (it does NOT need to be at an exact 20 cm / 25 cm spot; as long as it is not "
            "far off to the table edge/corner) AND its position clearly changed compared to the BEFORE image.\n"
            f"- `completed`: false if in the AFTER image the {target_object}'s position barely changed compared to "
            "the BEFORE image, OR it is still far off at the table edge/corner away from the front of the robot arm.\n"
            "Respond with ONLY a single JSON object:\n"
            '{"completed": true, "reason": "..."}'
        )

    def _build_verify_grasp_lift_prompt(self, target_object: str) -> str:
        return (
            "You are a robotic manipulation recovery verification judge.\n"
            f"Current task: {self.task}\n"
            f"Recovery goal: grasp the {target_object} firmly with the robot gripper and lift it slightly off the tabletop.\n"
            "You are given the third-person (head) camera view and optionally the close-up wrist camera view.\n"
            "Inspect the images carefully and judge whether the grasp-and-lift succeeded:\n"
            f"- `completed`: true ONLY if the {target_object} is securely held inside the closed gripper fingers "
            "and lifted off the table (ready to hand over to the base policy); false if the gripper is empty, "
            f"missed the {target_object}, or the {target_object} is still lying on the table.\n"
            "Respond with ONLY a single JSON object:\n"
            '{"completed": true, "reason": "..."}'
        )

    def _call_vlm_raw(self, prompt: str, images_rgb: np.ndarray | list[np.ndarray]) -> str:
        img_list = images_rgb if isinstance(images_rgb, list) else [images_rgb]
        imgs_b64 = [self._encode_jpeg_b64(img) for img in img_list]
        if self.config.vlm_provider == "deepseek":
            api_key = self.config.vlm_api_key.strip()
            if not api_key:
                raise RuntimeError(
                    "grasp_recovery.vlm_api_key is empty for deepseek provider; set DEEPSEEK_API_KEY."
                )
            url = self.config.vlm_base_url.rstrip("/") + "/chat/completions"
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for b64 in imgs_b64:
                content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
            payload = {
                "model": self.config.vlm_model,
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 512,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {api_key}",
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.vlm_timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            raw = msg.get("content") or msg.get("reasoning_content") or ""
            return str(raw)

        payload = {
            "prompt": prompt,
            "images": imgs_b64,
            "max_new_tokens": 384,
        }
        req = urllib.request.Request(
            self.config.vlm_service_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.config.vlm_timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body.get("text") or body.get("response") or body.get("output") or json.dumps(body))

    def _extract_json_dict(self, raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                obj, _ = decoder.raw_decode(text[match.start() :])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        return None

    def _parse_response(self, raw_text: str, candidate_objects: list[str]) -> dict[str, Any]:
        parsed = self._extract_json_dict(raw_text)
        if parsed is None:
            return {
                "object_in_gripper": False,
                "decision": "RETURN_TO_POLICY",
                "target_object": None,
                "reason": f"Unparseable VLM response: {raw_text.strip()[:160]}",
            }

        in_gripper = self._as_bool(parsed.get("object_in_gripper"), default=False)
        tipped_over = self._as_bool(parsed.get("tipped_over"), default=False)
        empty_plate_visible = self._as_bool(parsed.get("separate_empty_plate_visible"), default=True)
        on_plate = self._as_bool(parsed.get("on_or_touching_plate"), default=False)
        decision = str(parsed.get("decision", "RETURN_TO_POLICY")).strip().upper()
        target = parsed.get("target_object")
        reason = str(parsed.get("reason", "")).strip()

        # Hard safety rules: never run grasp recovery if object is already held, tipped over, or on the target plate.
        if in_gripper:
            decision = "RETURN_TO_POLICY"
            target = None
            if not reason:
                reason = "Object is already held in the gripper; returning to base policy."
        elif tipped_over:
            decision = "RETURN_TO_POLICY"
            target = None
            if not reason:
                reason = "Object is tipped over; returning to base policy (human intervention needed)."
        elif on_plate or (not empty_plate_visible):
            decision = "RETURN_TO_POLICY"
            target = None
            if not reason:
                reason = "Object is already on/overlapping the target plate (no separate empty plate visible); returning to base policy."

        if decision in {"CONTINUE", "HUMAN_ESCALATE"}:
            decision = "RETURN_TO_POLICY"
        if decision not in {"GRASP_RECOVERY", "RETURN_TO_POLICY"}:
            decision = "RETURN_TO_POLICY"
            target = None

        if decision == "GRASP_RECOVERY":
            if not isinstance(target, str) or target.strip() not in candidate_objects:
                matched = None
                if isinstance(target, str):
                    for cand in candidate_objects:
                        if cand.lower() == target.strip().lower():
                            matched = cand
                            break
                if matched is not None:
                    target = matched
                elif len(candidate_objects) == 1:
                    target = candidate_objects[0]
                else:
                    decision = "RETURN_TO_POLICY"
                    target = None
                    reason = f"VLM target {target!r} not in allowed list {candidate_objects}; returning to policy."
        else:
            target = None

        return {
            "object_in_gripper": in_gripper,
            "tipped_over": tipped_over,
            "separate_empty_plate_visible": empty_plate_visible,
            "on_or_touching_plate": on_plate,
            "decision": decision,
            "target_object": target,
            "reason": reason,
        }

    def _parse_verify_response(self, raw_text: str) -> dict[str, Any]:
        parsed = self._extract_json_dict(raw_text)
        if parsed is None:
            return {"completed": False, "reason": f"Unparseable VLM verify response: {raw_text.strip()[:160]}"}
        completed = self._as_bool(parsed.get("completed"), default=False)
        reason = str(parsed.get("reason", "")).strip()
        return {"completed": completed, "reason": reason}

    def diagnose(
        self,
        image_rgb: np.ndarray,
        candidate_objects: list[str],
        mode: str = "place_reset",
    ) -> dict[str, Any]:
        prompt = self._build_prompt(candidate_objects, mode=mode)
        raw_text = self._call_vlm_raw(prompt, image_rgb)
        return self._parse_response(raw_text, candidate_objects)

    def verify_placement(
        self,
        after_image_rgb: np.ndarray,
        target_object: str,
        before_image_rgb: np.ndarray | None = None,
    ) -> dict[str, Any]:
        images = [before_image_rgb, after_image_rgb] if before_image_rgb is not None else [after_image_rgb]
        prompt = self._build_verify_prompt(target_object, has_before_image=before_image_rgb is not None)
        raw_text = self._call_vlm_raw(prompt, images)
        return self._parse_verify_response(raw_text)

    def verify_grasp_lift(
        self,
        images_rgb: list[np.ndarray],
        target_object: str,
    ) -> dict[str, Any]:
        prompt = self._build_verify_grasp_lift_prompt(target_object)
        raw_text = self._call_vlm_raw(prompt, images_rgb)
        return self._parse_verify_response(raw_text)


class GraspPlannerWorkerClient:
    """Persistent cross-env subprocess client to `real_piper.grasp_recovery_worker`."""

    def __init__(self, config: GraspRecoveryConfig) -> None:
        self.config = config
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self.q_obs: np.ndarray = np.array([0.0, 0.45, -0.55, 0.0, 0.85, 0.0], dtype=np.float64)
        self.q_handover: np.ndarray = self.q_obs.copy()
        self.joint_lower: np.ndarray | None = None
        self.joint_upper: np.ndarray | None = None
        self.gripper_range_m: tuple[float, float] = (0.0, 0.07)
        self.flat_gripper_close_duration_s: float = 1.5

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = [
            self.config.python_executable,
            "-m",
            "real_piper.grasp_recovery_worker",
            "--config",
            self.config.config_yaml,
            "--detector",
            self.config.detector,
            "--planner",
            self.config.planner,
            "--handover-pos",
            *(str(float(v)) for v in self.config.handover_pos),
        ]
        if self.config.use_wrist:
            cmd.append("--use-wrist")

        LOGGER.info("Starting GraspRecovery worker: %s (cwd=%s)", " ".join(cmd), self.config.repo_dir)
        self._proc = subprocess.Popen(
            cmd,
            cwd=self.config.repo_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        ready = self._readline_json(timeout_s=self.config.startup_timeout_s)
        if ready.get("status") != "ready":
            self.close()
            raise RuntimeError(f"GraspRecovery worker failed to initialize: {ready}")

        self.q_obs = np.asarray(ready["q_obs"], dtype=np.float64).reshape(6)
        self.q_handover = np.asarray(ready["q_handover"], dtype=np.float64).reshape(6)
        self.joint_lower = np.asarray(ready["joint_lower"], dtype=np.float64).reshape(6)
        self.joint_upper = np.asarray(ready["joint_upper"], dtype=np.float64).reshape(6)
        gr = ready.get("gripper_range", [0.0, 0.07])
        self.gripper_range_m = (float(gr[0]), float(gr[1]))
        self.flat_gripper_close_duration_s = float(ready.get("flat_gripper_close_duration_s", 1.5))
        LOGGER.info(
            "GraspRecovery worker ready (detector=%s, planner=%s, use_wrist=%s).",
            self.config.detector,
            self.config.planner,
            self.config.use_wrist,
        )

    def _readline_json(self, timeout_s: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        ready_r, _, _ = select.select([fd], [], [], timeout_s)
        if not ready_r:
            raise TimeoutError(f"GraspRecovery worker did not respond within {timeout_s:.1f}s.")
        line = self._proc.stdout.readline()
        if not line:
            code = self._proc.poll()
            raise RuntimeError(f"GraspRecovery worker exited unexpectedly (code={code}).")
        return json.loads(line)

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                raise RuntimeError("GraspRecovery worker is not running.")
            assert self._proc.stdin is not None
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
            return self._readline_json(timeout_s=self.config.request_timeout_s)

    def _save_rgbd_temp(self, color_bgr: np.ndarray, depth_m: np.ndarray) -> str:
        fd, path = tempfile.mkstemp(prefix="grasp_rec_", suffix=".npz")
        os.close(fd)
        np.savez(path, color_bgr=color_bgr, depth_m=depth_m)
        return path

    def plan_wrist_look(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        target_object: str,
        q_curr_rad: np.ndarray,
        lift_height_m: float | None = None,
        grasp_z_offset_m: float = 0.0,
    ) -> dict[str, Any]:
        npz_path = self._save_rgbd_temp(color_bgr, depth_m)
        try:
            payload: dict[str, Any] = {
                "cmd": "plan_wrist_look",
                "npz_path": npz_path,
                "target_object": target_object,
                "q_curr": np.asarray(q_curr_rad, dtype=np.float64).tolist(),
                "use_wrist": self.config.use_wrist,
                "handover_pos": list(self.config.handover_pos),
                "grasp_z_offset_m": float(grasp_z_offset_m),
            }
            if lift_height_m is not None:
                payload["lift_height_m"] = float(lift_height_m)
            return self._rpc(payload)
        finally:
            try:
                os.unlink(npz_path)
            except OSError:
                pass

    def plan_grasp(
        self,
        color_bgr: np.ndarray,
        depth_m: np.ndarray,
        camera: str,
        target_object: str,
        q_curr_rad: np.ndarray,
        lift_height_m: float | None = None,
        grasp_z_offset_m: float = 0.0,
    ) -> dict[str, Any]:
        npz_path = self._save_rgbd_temp(color_bgr, depth_m)
        try:
            payload: dict[str, Any] = {
                "cmd": "plan_grasp",
                "npz_path": npz_path,
                "camera": camera,
                "target_object": target_object,
                "q_curr": np.asarray(q_curr_rad, dtype=np.float64).tolist(),
                "handover_pos": list(self.config.handover_pos),
                "grasp_z_offset_m": float(grasp_z_offset_m),
            }
            if lift_height_m is not None:
                payload["lift_height_m"] = float(lift_height_m)
            return self._rpc(payload)
        finally:
            try:
                os.unlink(npz_path)
            except OSError:
                pass

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.terminate()
            except Exception:
                pass
        finally:
            self._proc = None


class GraspRecoveryController:
    """Frame-stepped state machine embedded in `record_loop` for autonomous grasp recovery."""

    def __init__(
        self,
        config: GraspRecoveryConfig,
        *,
        task: str | None,
        worker: GraspPlannerWorkerClient,
        task_profile_id: str | None = None,
    ) -> None:
        self.config = config
        self.task = task or ""
        self.task_profile_id = task_profile_id
        self.worker = worker
        self.recovery_mode = resolve_recovery_mode(config.mode, task_profile_id=task_profile_id, task=self.task)
        self.effective_lift_height_m: float | None = (
            float(config.lift_height_m)
            if config.lift_height_m is not None
            else (0.05 if self.recovery_mode == "grasp_lift" else None)
        )
        self.effective_grasp_z_offset_m: float = (
            float(config.grasp_z_offset_m)
            if config.grasp_z_offset_m is not None
            else (-0.005 if self.recovery_mode == "grasp_lift" else 0.0)
        )
        self.candidate_objects = infer_candidate_objects(task, config.candidate_objects)
        if self.recovery_mode == "grasp_lift" and config.detector == "yolo":
            LOGGER.warning(
                "[GraspRecovery] mode='grasp_lift' (e.g. insert_ring_onto_peg / 'blue ring') works best "
                "with `--grasp_recovery.detector=qwen3vl`; YOLO-World may fail to detect 'blue ring'."
            )
        self.vlm = GraspDiagnosisVLM(config, task=self.task)

        self.state: str = "IDLE"
        self.attempt_count: int = 0
        self.current_attempt_id: int = 0
        self.attempt_start_frame: int | None = None
        self.target_object: str | None = None
        self.current_stage: str = ""
        self.last_diagnosis: dict[str, Any] | None = None
        self.cooldown_until_t: float = 0.0

        self._queue: deque[tuple[str, dict[str, float]]] = deque()
        self._bg_thread: threading.Thread | None = None
        self._bg_result: dict[str, Any] | None = None
        self._bg_error: str | None = None
        self._cancel_event = threading.Event()
        self._pending_grasp_plan: dict[str, Any] | None = None
        self._pre_recovery_head_rgb: np.ndarray | None = None
        self._human_alert_logged: bool = False

    def format_recovery_language(self, target_object: str | None = None) -> str:
        target = target_object or self.target_object
        if not target:
            return "grasp_recovery"
        if self.recovery_mode == "grasp_lift":
            lift_cm = (self.effective_lift_height_m or 0.05) * 100.0
            return f"grasp {target} and lift {lift_cm:.0f}cm for handover"
        return f"grasp {target} and place 25cm in front of base"

    def begin_episode(self) -> None:
        self.abort()
        self.attempt_count = 0
        self.current_attempt_id = 0
        self.cooldown_until_t = 0.0

    @property
    def is_active(self) -> bool:
        return self.state != "IDLE"

    @property
    def is_holding_for_human(self) -> bool:
        return self.state == "HUMAN_ESCALATE_WAIT"

    def can_trigger(self, now_t: float | None = None) -> bool:
        t = time.monotonic() if now_t is None else now_t
        if self.state != "IDLE":
            return False
        if t < self.cooldown_until_t:
            return False
        return self.attempt_count < self.config.max_attempts_per_episode

    def should_auto_trigger(self, event: dict[str, Any]) -> bool:
        """Check whether a detector event is allowed to auto-trigger grasp_recovery."""
        mode = self.config.auto_trigger_sources
        if mode == "none":
            return False
        kind = str(event.get("kind", "")).lower()
        if kind == "placement_tracking_lost":
            return False
        if mode == "all":
            return True
        # mode == "vlac": only VLAC progress/stall events auto-trigger; SAM2 placement_misaligned routes to human.
        source = str(event.get("source", "")).lower()
        if source in {"sam2", "placement"} or kind == "placement_misaligned":
            return False
        return source == "vlac" or not source

    def abort(self) -> tuple[int | None, int]:
        """Immediately abort any active grasp recovery (e.g. when human presses `i`)."""
        self._cancel_event.set()
        start_frame = self.attempt_start_frame
        attempt_id = self.current_attempt_id
        self.state = "IDLE"
        self._queue.clear()
        self._bg_result = None
        self._bg_error = None
        self._pending_grasp_plan = None
        self._pre_recovery_head_rgb = None
        self.attempt_start_frame = None
        self.target_object = None
        self.current_stage = ""
        self._human_alert_logged = False
        return start_frame, attempt_id

    def trigger(self, obs: dict[str, Any], *, fps: int, frame_index: int, force: bool = False) -> bool:
        """Start grasp recovery from VLAC/SAM2 stall or manual 'b' key: retreat to `q_obs` first."""
        if force:
            if self.state != "IDLE":
                return False
        elif not self.can_trigger():
            return False
        self._cancel_event.clear()
        self.attempt_count += 1
        self.current_attempt_id = self.attempt_count
        self.attempt_start_frame = frame_index
        self.target_object = None
        self.last_diagnosis = None
        self._bg_result = None
        self._bg_error = None
        self._pending_grasp_plan = None
        self._human_alert_logged = False
        self._queue.clear()

        if self.config.retreat_before_diagnose:
            q_curr = obs_to_q_rad(obs)
            # CRITICAL: preserve current gripper width during retreat so a held object is never dropped!
            g_curr_m = obs_gripper_mm(obs) * 1e-3
            traj = build_quintic_trajectory(
                q_curr,
                self.worker.q_obs,
                g_curr_m,
                g_curr_m,
                duration_s=self.config.segment_duration_s,
                fps=fps,
                stage="retreat_to_obs",
                joint_lower=self.worker.joint_lower,
                joint_upper=self.worker.joint_upper,
                gripper_range_m=self.worker.gripper_range_m,
            )
            traj.extend(
                build_hold_trajectory(
                    self.worker.q_obs,
                    g_curr_m,
                    duration_s=self.config.settle_s,
                    fps=fps,
                    stage="retreat_settle",
                    joint_lower=self.worker.joint_lower,
                    joint_upper=self.worker.joint_upper,
                    gripper_range_m=self.worker.gripper_range_m,
                )
            )
            self._queue.extend(traj)
            self.state = "RETREAT_TO_OBS"
            self.current_stage = "retreat_to_obs"
            LOGGER.warning(
                "[GraspRecovery #%d] VLAC stall detected -> retreating to q_obs (preserving gripper=%.1fmm) "
                "before VLM diagnosis.",
                self.current_attempt_id,
                g_curr_m * 1000.0,
            )
        else:
            self._start_diagnosis(obs)
        return True

    def _start_bg(self, fn: Any, *args: Any) -> None:
        self._bg_result = None
        self._bg_error = None

        def _runner() -> None:
            try:
                res = fn(*args)
                if not self._cancel_event.is_set():
                    self._bg_result = res
            except Exception as exc:
                if not self._cancel_event.is_set():
                    LOGGER.exception("[GraspRecovery] Background task failed.")
                    self._bg_error = str(exc)

        self._bg_thread = threading.Thread(target=_runner, daemon=True)
        self._bg_thread.start()

    def _start_diagnosis(self, obs: dict[str, Any]) -> None:
        head_rgb = obs.get(self.config.head_camera_key)
        if head_rgb is None:
            self._enter_human_escalate(f"Missing head camera {self.config.head_camera_key!r} in obs.")
            return
        self.state = "DIAGNOSING"
        self.current_stage = "vlm_diagnose"
        img_copy = np.asarray(head_rgb, dtype=np.uint8).copy()
        self._pre_recovery_head_rgb = img_copy.copy()
        LOGGER.info(
            "[GraspRecovery #%d] Running VLM diagnosis (%s, mode=%s)...",
            self.current_attempt_id,
            self.config.vlm_provider,
            self.recovery_mode,
        )
        self._start_bg(self.vlm.diagnose, img_copy, list(self.candidate_objects), self.recovery_mode)

    def _start_manual_review(self, diagnosis: dict[str, Any]) -> None:
        self.state = "AWAITING_REVIEW"
        self.current_stage = "human_review"

        def _prompt_operator() -> dict[str, Any]:
            print("\n" + "=" * 68, flush=True)
            print(f"[GraspRecovery #{self.current_attempt_id}] VLM 诊断结果复核:", flush=True)
            print(f"  - 物体是否在夹爪中: {diagnosis.get('object_in_gripper')}", flush=True)
            print(f"  - VLM 建议决策    : {diagnosis.get('decision')}", flush=True)
            print(f"  - VLM 建议目标物体: {diagnosis.get('target_object')}", flush=True)
            print(f"  - VLM 诊断理由    : {diagnosis.get('reason')}", flush=True)
            print("-" * 68, flush=True)
            print("请选择操作 (任意时刻按 'i' 进入人工干预，按 'p' 切回原始策略):", flush=True)
            print("  [Enter / y] 同意并执行 VLM 建议", flush=True)
            for idx, obj in enumerate(self.candidate_objects, start=1):
                q_text = resolve_detector_query(obj, self.config.detector_query_override)
                if self.recovery_mode == "grasp_lift":
                    lift_cm = (self.effective_lift_height_m or 0.05) * 100.0
                    action_hint = f"抓取 '{obj}' (检测词: '{q_text}') 并抬高 {lift_cm:.0f}cm (不放下)"
                else:
                    action_hint = f"抓取 '{obj}' (检测词: '{q_text}') 并放到正前方 25cm"
                print(f"  [{idx}] 执行抓取技能: {action_hint}", flush=True)
            return_choice_idx = len(self.candidate_objects) + 1
            print(f"  [{return_choice_idx} / p / c] 回到原始策略继续执行", flush=True)
            print("=" * 68, flush=True)
            try:
                if sys.stdin.isatty():
                    termios.tcflush(sys.stdin, termios.TCIFLUSH)
            except Exception:
                pass
            while not self._cancel_event.is_set():
                try:
                    raw = input(
                        f"请输入选项 [Enter/y/1..{return_choice_idx}/p/c]: "
                    ).strip()
                except EOFError:
                    return {"decision": "RETURN_TO_POLICY", "target_object": None, "reason": "EOF on manual review"}
                lower = raw.lower()
                if lower in {"", "y", "yes"}:
                    return dict(diagnosis)
                if lower in {"p", "c", str(return_choice_idx)}:
                    return {"decision": "RETURN_TO_POLICY", "target_object": None, "reason": "Operator chose return to policy"}
                if lower.isdigit():
                    k = int(lower)
                    if 1 <= k <= len(self.candidate_objects):
                        return {
                            "decision": "GRASP_RECOVERY",
                            "target_object": self.candidate_objects[k - 1],
                            "reason": f"Operator selected grasp object #{k}",
                        }
                print(
                    f"无效输入 {raw!r}，请重新输入 [Enter/y/1..{return_choice_idx}/p/c]：",
                    flush=True,
                )
            return {"decision": "RETURN_TO_POLICY", "target_object": None, "reason": "Manual review cancelled"}

        self._start_bg(_prompt_operator)

    def _enter_human_escalate(self, reason: str) -> None:
        self.state = "HUMAN_ESCALATE_WAIT"
        self.current_stage = "human_escalate_wait"
        if not self._human_alert_logged:
            LOGGER.warning(
                "\n[GraspRecovery #%d] >>> 需要人工干预: %s <<<\n"
                "机械臂已安全保持当前姿态，请确认后按下 'i' 键进入人工干预接管！",
                self.current_attempt_id,
                reason,
            )
            self._human_alert_logged = True

    def _enqueue_grasp_execution(self, obs: dict[str, Any], plan: dict[str, Any], *, fps: int) -> None:
        q_curr = obs_to_q_rad(obs)
        g_curr_m = obs_gripper_mm(obs) * 1e-3
        open_width = float(plan["open_width"])
        q_pre = np.asarray(plan["q_pre"], dtype=np.float64)
        approach_qs = [np.asarray(q, dtype=np.float64) for q in plan["approach_qs"]]
        q_lift = np.asarray(plan["q_lift"], dtype=np.float64)
        is_flat = bool(plan.get("is_flat_fallback", False))
        seg_t = self.config.segment_duration_s
        jl, ju, gr = self.worker.joint_lower, self.worker.joint_upper, self.worker.gripper_range_m

        traj: list[tuple[str, dict[str, float]]] = []
        # 1. Pre-open gripper at current pose
        traj.extend(
            build_quintic_trajectory(
                q_curr, q_curr, g_curr_m, open_width,
                duration_s=0.45, fps=fps, stage="open_gripper",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        # 2. Move to pre-grasp pose
        traj.extend(
            build_quintic_trajectory(
                q_curr, q_pre, open_width, open_width,
                duration_s=seg_t, fps=fps, stage="pre_grasp",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        # 3. Approach along grasp axis waypoints
        prev_q = q_pre
        per_wp = max((seg_t * 0.8) / max(len(approach_qs), 1), 0.18)
        for q_wp in approach_qs:
            traj.extend(
                build_quintic_trajectory(
                    prev_q, q_wp, open_width, open_width,
                    duration_s=per_wp, fps=fps, stage="approach_grasp",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            prev_q = q_wp
        # 4. Close gripper
        close_dur = self.worker.flat_gripper_close_duration_s if is_flat else 0.75
        traj.extend(
            build_quintic_trajectory(
                prev_q, prev_q, open_width, gr[0],
                duration_s=close_dur, fps=fps, stage="close_gripper",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        traj.extend(
            build_hold_trajectory(
                prev_q, gr[0], duration_s=0.25, fps=fps, stage="close_settle",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        # 5. Lift vertically (keep gripper closed)
        traj.extend(
            build_quintic_trajectory(
                prev_q, q_lift, gr[0], gr[0],
                duration_s=seg_t * 0.8, fps=fps, stage="lift_object",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        traj.extend(
            build_hold_trajectory(
                q_lift, gr[0], duration_s=0.25, fps=fps, stage="lift_verify_settle",
                joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
            )
        )
        self._pending_grasp_plan = plan
        self._queue.clear()
        self._queue.extend(traj)
        self.state = "EXECUTING_GRASP"
        self.current_stage = "open_gripper"

    def step(self, obs: dict[str, Any], robot: Any, *, fps: int) -> dict[str, Any]:
        """Advance state machine by 1 control frame.

        Returns a dict describing what `record_loop` should do on this frame:
          - `action`: dict[str, float] | None  (None => hold measured pose)
          - `hold_pose`: bool
          - `stage`: str
          - `handover_complete`: bool (True => reset policy, set cooldown, return to pi0.5)
          - `cancelled_to_policy`: bool (True => return to pi0.5 without marking grasp success)
          - `outcome_update`: int | None (1 or 0 to backfill `is_recovery_success`)
        """
        result: dict[str, Any] = {
            "action": None,
            "hold_pose": True,
            "is_grasp_motion": False,
            "stage": self.current_stage,
            "handover_complete": False,
            "cancelled_to_policy": False,
            "outcome_update": None,
        }
        if self.state == "IDLE":
            return result

        # 1. RETREAT_TO_OBS -> DIAGNOSING
        if self.state == "RETREAT_TO_OBS":
            if self._queue:
                stage, act = self._queue.popleft()
                self.current_stage = stage
                result.update(action=act, hold_pose=False, stage=stage)
                return result
            self._start_diagnosis(obs)
            result["stage"] = self.current_stage
            return result

        # 2. DIAGNOSING -> AWAITING_REVIEW (manual) or execute decision (auto)
        if self.state == "DIAGNOSING":
            if self._bg_error is not None:
                err = self._bg_error
                self._bg_error = None
                self._enter_human_escalate(f"VLM 诊断失败 ({err})")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            if self._bg_result is None:
                return result
            diag = self._bg_result
            self._bg_result = None
            self.last_diagnosis = diag
            LOGGER.info("[GraspRecovery #%d] VLM diagnosis: %s", self.current_attempt_id, diag)
            if self.config.review_mode == "manual":
                self._start_manual_review(diag)
                result["stage"] = self.current_stage
                return result
            return self._apply_decision(diag, obs, robot, fps=fps)

        # 3. AWAITING_REVIEW (manual operator confirmation)
        if self.state == "AWAITING_REVIEW":
            if self._bg_error is not None:
                err = self._bg_error
                self._bg_error = None
                self._enter_human_escalate(f"人工复核输入异常 ({err})")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            if self._bg_result is None:
                return result
            decision_dict = self._bg_result
            self._bg_result = None
            return self._apply_decision(decision_dict, obs, robot, fps=fps)

        # 4. PLANNING_WRIST_LOOK (head RGB-D -> q_look or direct head grasp)
        if self.state == "PLANNING_WRIST_LOOK":
            if self._bg_error is not None:
                err = self._bg_error
                self._bg_error = None
                self._enter_human_escalate(f"头相机粗定位失败 ({err})")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            if self._bg_result is None:
                return result
            resp = self._bg_result
            self._bg_result = None
            if not resp.get("ok"):
                self._enter_human_escalate(f"头相机抓取规划失败: {resp.get('error')}")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            if resp.get("needs_wrist_capture"):
                q_curr = obs_to_q_rad(obs)
                g_curr_m = obs_gripper_mm(obs) * 1e-3
                q_look = np.asarray(resp["q_look"], dtype=np.float64)
                traj = build_quintic_trajectory(
                    q_curr, q_look, g_curr_m, g_curr_m,
                    duration_s=self.config.segment_duration_s, fps=fps, stage="wrist_look",
                    joint_lower=self.worker.joint_lower, joint_upper=self.worker.joint_upper,
                    gripper_range_m=self.worker.gripper_range_m,
                )
                traj.extend(
                    build_hold_trajectory(
                        q_look, g_curr_m, duration_s=self.config.settle_s, fps=fps, stage="wrist_look_settle",
                        joint_lower=self.worker.joint_lower, joint_upper=self.worker.joint_upper,
                        gripper_range_m=self.worker.gripper_range_m,
                    )
                )
                self._queue.clear()
                self._queue.extend(traj)
                self.state = "MOVING_TO_WRIST_LOOK"
                self.current_stage = "wrist_look"
                stage, act = self._queue.popleft()
                result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
                return result
            # Head-only fallback directly returned grasp plan
            self._enqueue_grasp_execution(obs, resp, fps=fps)
            stage, act = self._queue.popleft()
            result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
            return result

        # 5. MOVING_TO_WRIST_LOOK -> PLANNING_GRASP (wrist RGB-D)
        if self.state == "MOVING_TO_WRIST_LOOK":
            if self._queue:
                stage, act = self._queue.popleft()
                self.current_stage = stage
                result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
                return result
            try:
                w_bgr, w_depth_m = extract_orbbec_rgbd(robot, self.config.wrist_camera_key)
            except Exception as exc:
                self._enter_human_escalate(f"读取腕部 RGB-D 失败: {exc}")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            q_curr = obs_to_q_rad(obs)
            det_query = resolve_detector_query(
                self.target_object or "object", self.config.detector_query_override
            )
            self.state = "PLANNING_GRASP"
            self.current_stage = "plan_wrist_grasp"
            LOGGER.info(
                "[GraspRecovery #%d] Planning fine grasp on wrist RGB-D for '%s' (detector query='%s')...",
                self.current_attempt_id,
                self.target_object,
                det_query,
            )
            self._start_bg(
                self.worker.plan_grasp,
                w_bgr,
                w_depth_m,
                "wrist",
                det_query,
                q_curr,
                self.effective_lift_height_m,
                self.effective_grasp_z_offset_m,
            )
            result.update(is_grasp_motion=True, stage=self.current_stage)
            return result

        # 6. PLANNING_GRASP -> EXECUTING_GRASP
        if self.state == "PLANNING_GRASP":
            if self._bg_error is not None:
                err = self._bg_error
                self._bg_error = None
                self._enter_human_escalate(f"腕部 GraspGenX 规划异常 ({err})")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            if self._bg_result is None:
                result.update(is_grasp_motion=True, stage=self.current_stage)
                return result
            resp = self._bg_result
            self._bg_result = None
            if not resp.get("ok"):
                self._enter_human_escalate(f"腕部未找到可行抓取: {resp.get('error')}")
                result["outcome_update"] = 0
                result["stage"] = self.current_stage
                return result
            self._enqueue_grasp_execution(obs, resp, fps=fps)
            stage, act = self._queue.popleft()
            result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
            return result

        # 7. EXECUTING_GRASP -> Branch by recovery_mode:
        #    - "grasp_lift": stop at lifted pose (keep holding!) and run 2nd VLM verification immediately.
        #    - "place_reset": place 25cm in front -> release -> retreat to q_obs -> run 2nd VLM verification.
        if self.state == "EXECUTING_GRASP":
            if self._queue:
                stage, act = self._queue.popleft()
                self.current_stage = stage
                result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
                return result

            if self.recovery_mode == "grasp_lift":
                return self._start_grasp_lift_verification(obs)

            plan = self._pending_grasp_plan or {}
            q_curr = obs_to_q_rad(obs)
            q_place_above = np.asarray(
                plan.get("q_place_above", plan.get("q_handover", self.worker.q_handover)),
                dtype=np.float64,
            )
            q_place = np.asarray(
                plan.get("q_place", q_place_above),
                dtype=np.float64,
            )
            open_width = float(plan.get("open_width", self.worker.gripper_range_m[1]))
            seg_t = self.config.segment_duration_s
            jl, ju, gr = self.worker.joint_lower, self.worker.joint_upper, self.worker.gripper_range_m

            LOGGER.info(
                "[GraspRecovery #%d] Lift completed (gripper=%.1fmm). Placing object 25cm in front of base and releasing...",
                self.current_attempt_id,
                obs_gripper_mm(obs),
            )
            traj: list[tuple[str, dict[str, float]]] = []
            # 1. Move above 20cm placement pose (gripper closed)
            traj.extend(
                build_quintic_trajectory(
                    q_curr, q_place_above, gr[0], gr[0],
                    duration_s=seg_t, fps=fps, stage="place_above",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            # 2. Lower to 20cm placement pose (gripper closed)
            traj.extend(
                build_quintic_trajectory(
                    q_place_above, q_place, gr[0], gr[0],
                    duration_s=seg_t * 0.7, fps=fps, stage="place_down",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            # 3. Release gripper at 20cm placement pose
            traj.extend(
                build_quintic_trajectory(
                    q_place, q_place, gr[0], open_width,
                    duration_s=0.55, fps=fps, stage="release_gripper",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            traj.extend(
                build_hold_trajectory(
                    q_place, open_width, duration_s=0.25, fps=fps, stage="release_settle",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            # 4. Lift straight up (gripper open)
            traj.extend(
                build_quintic_trajectory(
                    q_place, q_place_above, open_width, open_width,
                    duration_s=seg_t * 0.65, fps=fps, stage="place_lift_up",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            # 5. Retreat back to unobstructed q_obs for 2nd VLM verification
            traj.extend(
                build_quintic_trajectory(
                    q_place_above, self.worker.q_obs, open_width, open_width,
                    duration_s=seg_t, fps=fps, stage="retreat_after_place",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            traj.extend(
                build_hold_trajectory(
                    self.worker.q_obs, open_width, duration_s=self.config.settle_s, fps=fps,
                    stage="retreat_verify_settle",
                    joint_lower=jl, joint_upper=ju, gripper_range_m=gr,
                )
            )
            self._queue.clear()
            self._queue.extend(traj)
            self.state = "MOVING_TO_PLACE_AND_RETREAT"
            self.current_stage = "place_above"
            stage, act = self._queue.popleft()
            result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
            return result

        # 8. MOVING_TO_PLACE_AND_RETREAT -> 2nd VLM verification on unobstructed q_obs head image
        if self.state == "MOVING_TO_PLACE_AND_RETREAT":
            if self._queue:
                stage, act = self._queue.popleft()
                self.current_stage = stage
                result.update(action=act, hold_pose=False, is_grasp_motion=True, stage=stage)
                return result

            head_rgb = obs.get(self.config.head_camera_key)
            if head_rgb is None:
                LOGGER.warning(
                    "[GraspRecovery #%d] 未找到头相机画面，无法执行 VLM 验证；切回原始策略并提示需要人工干预（请按 'i' 接管）！",
                    self.current_attempt_id,
                )
                self.state = "IDLE"
                self.cooldown_until_t = time.monotonic() + self.config.post_handover_cooldown_s
                result["handover_complete"] = True
                result["outcome_update"] = 0
                result["stage"] = "verify_failed_return"
                return result

            self.state = "VERIFYING_PLACEMENT"
            self.current_stage = "vlm_verify"
            img_copy = np.asarray(head_rgb, dtype=np.uint8).copy()
            before_img = (
                self._pre_recovery_head_rgb.copy()
                if self._pre_recovery_head_rgb is not None
                else None
            )
            LOGGER.info(
                "[GraspRecovery #%d] Running 2nd VLM verification (%s, %s) for '%s'...",
                self.current_attempt_id,
                self.config.vlm_provider,
                "before+after" if before_img is not None else "after-only",
                self.target_object,
            )
            self._start_bg(
                self.vlm.verify_placement,
                img_copy,
                self.target_object or "object",
                before_img,
            )
            result["stage"] = self.current_stage
            return result

        # 9. VERIFYING_PLACEMENT -> Complete (success or alert human) and return to base policy pi0.5
        if self.state == "VERIFYING_PLACEMENT":
            if self._bg_error is not None:
                err = self._bg_error
                self._bg_error = None
                LOGGER.warning(
                    "\n[GraspRecovery #%d] >>> VLM 结果验证失败 (%s)！已切回原始策略，提示需要人工干预（请按 'i' 键接管）！ <<<",
                    self.current_attempt_id,
                    err,
                )
                self.state = "IDLE"
                self.cooldown_until_t = time.monotonic() + self.config.post_handover_cooldown_s
                result["handover_complete"] = True
                result["outcome_update"] = 0
                result["stage"] = "verify_error_return"
                return result
            if self._bg_result is None:
                return result
            verify_res = self._bg_result
            self._bg_result = None
            completed = bool(verify_res.get("completed", False))
            v_reason = str(verify_res.get("reason", ""))
            self.state = "IDLE"
            self.cooldown_until_t = time.monotonic() + self.config.post_handover_cooldown_s
            result["handover_complete"] = True
            if completed:
                done_msg = (
                    f"已成功夹起并抬高 '{self.target_object}'"
                    if self.recovery_mode == "grasp_lift"
                    else f"已成功将 '{self.target_object}' 放置到机械臂正前方 25cm 处"
                )
                LOGGER.warning(
                    "\n[GraspRecovery #%d] >>> 已完成：VLM 确认 %s (%s)，切回原始策略！ <<<",
                    self.current_attempt_id,
                    done_msg,
                    v_reason,
                )
                result["outcome_update"] = 1
                result["stage"] = "verify_success_return"
            else:
                fail_msg = (
                    f"未能成功夹起 '{self.target_object}'"
                    if self.recovery_mode == "grasp_lift"
                    else f"'{self.target_object}' 未成功放置到位"
                )
                LOGGER.warning(
                    "\n[GraspRecovery #%d] >>> 未完成：VLM 判定 %s (%s)！已切回原始策略，提示需要人工干预（请按 'i' 键接管）！ <<<",
                    self.current_attempt_id,
                    fail_msg,
                    v_reason,
                )
                result["outcome_update"] = 0
                result["stage"] = "verify_failed_return"
            return result

        # 10. HUMAN_ESCALATE_WAIT: hold pose safely until operator presses 'i' or 'p'
        if self.state == "HUMAN_ESCALATE_WAIT":
            result["hold_pose"] = True
            result["stage"] = "human_escalate_wait"
            return result

        return result

    def _apply_decision(
        self,
        decision_dict: dict[str, Any],
        obs: dict[str, Any],
        robot: Any,
        *,
        fps: int,
    ) -> dict[str, Any]:
        del fps
        result: dict[str, Any] = {
            "action": None,
            "hold_pose": True,
            "is_grasp_motion": False,
            "stage": self.current_stage,
            "handover_complete": False,
            "cancelled_to_policy": False,
            "outcome_update": None,
        }
        decision = str(decision_dict.get("decision", "RETURN_TO_POLICY")).upper()
        reason = str(decision_dict.get("reason", ""))

        if decision in {"RETURN_TO_POLICY", "CONTINUE"} or not decision_dict.get("target_object"):
            if decision_dict.get("tipped_over"):
                LOGGER.warning(
                    "\n[GraspRecovery #%d] >>> VLM 检测到物体翻倒 (%s)！已切回原始策略，提示需要人工干预（请按 'i' 键扶正）！ <<<",
                    self.current_attempt_id,
                    reason or "tipped over",
                )
            else:
                LOGGER.info(
                    "[GraspRecovery #%d] Returning to base policy (%s).",
                    self.current_attempt_id,
                    reason or decision,
                )
            self.state = "IDLE"
            self.cooldown_until_t = time.monotonic() + self.config.post_handover_cooldown_s
            result["cancelled_to_policy"] = True
            result["stage"] = "return_to_policy"
            return result

        self.target_object = str(decision_dict["target_object"]).strip()
        det_query = resolve_detector_query(self.target_object, self.config.detector_query_override)
        try:
            head_bgr, head_depth_m = extract_orbbec_rgbd(robot, self.config.head_camera_key)
        except Exception as exc:
            self._enter_human_escalate(f"读取头相机 RGB-D 失败: {exc}")
            result["outcome_update"] = 0
            result["stage"] = self.current_stage
            return result

        q_curr = obs_to_q_rad(obs)
        self.state = "PLANNING_WRIST_LOOK"
        self.current_stage = "plan_head_coarse"
        LOGGER.info(
            "[GraspRecovery #%d] Starting grasp planning for '%s' (detector query='%s')...",
            self.current_attempt_id,
            self.target_object,
            det_query,
        )
        self._start_bg(
            self.worker.plan_wrist_look,
            head_bgr,
            head_depth_m,
            det_query,
            q_curr,
            self.effective_lift_height_m,
            self.effective_grasp_z_offset_m,
        )
        result["stage"] = self.current_stage
        return result

    def _start_grasp_lift_verification(self, obs: dict[str, Any]) -> dict[str, Any]:
        """In `grasp_lift` mode, verify object is held & lifted using head (+ wrist) images."""
        result: dict[str, Any] = {
            "action": None,
            "hold_pose": True,
            "is_grasp_motion": False,
            "stage": "vlm_verify",
            "handover_complete": False,
            "cancelled_to_policy": False,
            "outcome_update": None,
        }
        images: list[np.ndarray] = []
        head_rgb = obs.get(self.config.head_camera_key)
        if head_rgb is not None:
            images.append(np.asarray(head_rgb, dtype=np.uint8).copy())
        wrist_rgb = obs.get(self.config.wrist_camera_key)
        if wrist_rgb is not None:
            images.append(np.asarray(wrist_rgb, dtype=np.uint8).copy())
        if not images:
            LOGGER.warning(
                "[GraspRecovery #%d] 未找到相机画面，无法执行 VLM 夹持验证；切回原始策略并提示需要人工干预（请按 'i' 接管）！",
                self.current_attempt_id,
            )
            self.state = "IDLE"
            self.cooldown_until_t = time.monotonic() + self.config.post_handover_cooldown_s
            result["handover_complete"] = True
            result["outcome_update"] = 0
            result["stage"] = "verify_failed_return"
            return result

        self.state = "VERIFYING_PLACEMENT"
        self.current_stage = "vlm_verify"
        LOGGER.info(
            "[GraspRecovery #%d] Lift completed (gripper=%.1fmm). Running 2nd VLM grasp-lift verification (%s, %d view(s)) for '%s'...",
            self.current_attempt_id,
            obs_gripper_mm(obs),
            self.config.vlm_provider,
            len(images),
            self.target_object,
        )
        self._start_bg(self.vlm.verify_grasp_lift, images, self.target_object or "object")
        return result
