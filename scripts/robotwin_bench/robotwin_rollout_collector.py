#!/usr/bin/env python
"""Unified RoboTwin 2.0 rollout collector and evaluator for Evo-RL / RECAP.

Run inside the `evo-rl` conda environment while `RoboTwin/scripts/robotwin_oracle_server.py`
is running inside the `RoboTwin` conda environment.

Supported modes (`--mode`):
  - collect_recovery : Run base pi0.5 on seeds 30-99; on privileged trigger call Oracle
                       takeover and save dataset for `extract_recovery_segments.py`.
  - g2               : Run base pi0.5 + Pure Oracle takeover on seeds 100-249 -> D_G2.
  - g3               : Run base pi0.5 + recovery_policy + Fallback Oracle on seeds 100-249 -> D_G3.
  - eval_single      : Pure single-policy evaluation (G0 / G2 / G3) on seeds 1000-1099 (no Oracle, no recovery).
  - eval_joint       : Joint inference evaluation (G4: policy + recovery_policy, NO Oracle) on seeds 1000-1099.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from convert_robotwin_hdf5_to_lerobot import build_robotwin_lerobot_features  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.scripts.recording_hil import (  # noqa: E402
    ACPInferenceConfig,
    _capture_policy_runtime_state,
    _predict_policy_action_with_acp_inference,
)

CAMERA_TO_LR_KEY = {
    "head": "observation.images.head",
    "left_wrist": "observation.images.left_wrist",
    "right_wrist": "observation.images.right_wrist",
}


def _decode_rgb_jpg_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to decode JPEG image from RoboTwin server.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _decode_server_obs(obs_payload: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    images: dict[str, np.ndarray] = {}
    for cam_key, b64_str in obs_payload["images"].items():
        if cam_key in CAMERA_TO_LR_KEY:
            images[CAMERA_TO_LR_KEY[cam_key]] = _decode_rgb_jpg_b64(b64_str)
    state = np.asarray(obs_payload["state"], dtype=np.float32).reshape(-1)
    return images, state


class RoboTwinHTTPClient:
    def __init__(self, base_url: str, timeout_s: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        if not out.get("ok", False):
            raise RuntimeError(f"Server error on {endpoint}: {out}")
        return out

    def health(self) -> dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/health", timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reset(self, *, task_name: str, task_config: str, seed: int) -> dict[str, Any]:
        return self._post("/reset", {"task_name": task_name, "task_config": task_config, "seed": int(seed)})

    def step(self, action: np.ndarray, action_type: str = "qpos") -> dict[str, Any]:
        return self._post("/step", {"action": [float(x) for x in action.tolist()], "action_type": action_type})

    def oracle_takeover(self, *, save_freq: int = 15, lift_z_m: float = 0.08) -> dict[str, Any]:
        return self._post("/oracle_takeover", {"save_freq": int(save_freq), "lift_z_m": float(lift_z_m)})

    def reset_monitor_baseline(self) -> dict[str, Any]:
        return self._post("/reset_monitor_baseline", {})


class LoadedPolicyBundle:
    """Holds a resident policy + pre/post processors + optional CFG runtime states."""

    def __init__(self, pretrained_path: str, device: str = "cuda", acp: ACPInferenceConfig | None = None) -> None:
        self.pretrained_path = pretrained_path
        self.name = Path(pretrained_path).name
        self.acp = acp or ACPInferenceConfig()

        cfg = PreTrainedConfig.from_pretrained(pretrained_path)
        cfg.pretrained_path = pretrained_path
        cfg.device = device
        self.cfg = cfg
        self.device = torch.device(device)

        self.policy = make_policy(cfg=cfg, ds_meta=None)
        self.policy.eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=pretrained_path,
        )
        self.cond_state: dict[str, Any] | None = None
        self.uncond_state: dict[str, Any] | None = None
        self.reset()

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()
        if self.acp.enable and self.acp.use_cfg:
            self.cond_state = _capture_policy_runtime_state(self.policy)
            self.uncond_state = _capture_policy_runtime_state(self.policy)
        else:
            self.cond_state = None
            self.uncond_state = None

    def predict(self, obs_images: dict[str, np.ndarray], obs_state: np.ndarray, task: str) -> np.ndarray:
        obs_frame: dict[str, np.ndarray] = {"observation.state": obs_state}
        obs_frame.update(obs_images)
        action_tensor = _predict_policy_action_with_acp_inference(
            observation_frame=obs_frame,
            policy=self.policy,
            device=self.device,
            preprocessor=self.preprocessor,
            postprocessor=self.postprocessor,
            use_amp=bool(getattr(self.cfg, "use_amp", False)),
            task=task,
            robot_type="aloha_agilex",
            acp_inference=self.acp,
            cond_runtime_state=self.cond_state,
            uncond_runtime_state=self.uncond_state,
        )
        return action_tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)


def _make_record_frame(
    *,
    obs_images: dict[str, np.ndarray],
    obs_state: np.ndarray,
    executed_action: np.ndarray,
    policy_action: np.ndarray,
    task: str,
    is_intervention: float,
    is_recoverypolicy: float,
    recovery_attempt_id: int,
    is_recovery_success: int,
    recovery_language_id: str,
    recovery_language: str,
    collector_policy_id: str,
) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "action": executed_action.astype(np.float32),
        "observation.state": obs_state.astype(np.float32),
        "complementary_info.policy_action": policy_action.astype(np.float32),
        "complementary_info.is_intervention": np.array([float(is_intervention)], dtype=np.float32),
        "complementary_info.state": np.array([1.0 if is_intervention > 0.5 else 0.0], dtype=np.float32),
        "complementary_info.is_recoverypolicy": np.array([float(is_recoverypolicy)], dtype=np.float32),
        "complementary_info.recovery_attempt_id": np.array([int(recovery_attempt_id)], dtype=np.int64),
        "complementary_info.is_recovery_success": np.array([int(is_recovery_success)], dtype=np.int64),
        "complementary_info.recovery_language_id": str(recovery_language_id),
        "complementary_info.recovery_language": str(recovery_language),
        "complementary_info.collector_policy_id": str(collector_policy_id),
        "task": str(task),
    }
    frame.update(obs_images)
    return frame


def run_episode(
    *,
    client: RoboTwinHTTPClient,
    mode: str,
    task_name: str,
    task_config: str,
    main_task_text: str,
    seed: int,
    base_policy: LoadedPolicyBundle,
    recovery_policy: LoadedPolicyBundle | None,
    recovery_attempt_steps: int,
    recovery_max_replans: int,
    oracle_save_freq: int,
    record_frames: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reset_out = client.reset(task_name=task_name, task_config=task_config, seed=seed)
    obs_images, obs_state = _decode_server_obs(reset_out["obs"])
    base_policy.reset()
    if recovery_policy is not None:
        recovery_policy.reset()

    frames: list[dict[str, Any]] = []
    done = False
    success = False
    step_count = 0
    step_limit = int(reset_out["step_limit"])

    oracle_takeovers = 0
    oracle_frames = 0
    recovery_attempts = 0
    recovery_successes = 0
    recovery_frames = 0
    trigger_reasons: list[str] = []

    use_recovery = mode in {"g3", "eval_joint"}
    use_oracle = mode in {"collect_recovery", "g2", "g3"}

    if use_recovery and recovery_policy is None:
        raise ValueError(f"Mode '{mode}' requires --recovery-policy-path.")

    while not done:
        action = base_policy.predict(obs_images, obs_state, main_task_text)
        step_out = client.step(action, action_type="qpos")
        step_count = int(step_out["step_count"])
        success = bool(step_out["success"])
        done = bool(step_out["done"])
        monitor = step_out["monitor"]

        if record_frames:
            frames.append(
                _make_record_frame(
                    obs_images=obs_images,
                    obs_state=obs_state,
                    executed_action=action,
                    policy_action=action,
                    task=main_task_text,
                    is_intervention=0.0,
                    is_recoverypolicy=0.0,
                    recovery_attempt_id=0,
                    is_recovery_success=-1,
                    recovery_language_id="",
                    recovery_language="",
                    collector_policy_id=base_policy.name,
                )
            )

        obs_images, obs_state = _decode_server_obs(step_out["obs"])
        if done or not monitor.get("need_intervention", False):
            continue

        if mode == "eval_single":
            continue

        reason = str(monitor.get("reason", "UNKNOWN"))
        rec_lang_id = str(monitor.get("recovery_language_id", ""))
        rec_lang = str(monitor.get("recovery_language", ""))
        trigger_reasons.append(reason)
        logging.info("[seed=%d step=%d] Triggered %s -> mode=%s", seed, step_count, reason, mode)

        # ---- Branch A: Try Recovery Policy (g3 / eval_joint) ----
        recovered_by_policy = False
        if use_recovery and recovery_policy is not None:
            max_attempts = 1 + int(recovery_max_replans)
            for _ in range(max_attempts):
                if done:
                    break
                recovery_attempts += 1
                attempt_id = recovery_attempts
                recovery_policy.reset()
                attempt_frame_indices: list[int] = []
                attempt_succeeded = False

                for _ in range(int(recovery_attempt_steps)):
                    if done:
                        break
                    rec_action = recovery_policy.predict(obs_images, obs_state, rec_lang)
                    rec_step = client.step(rec_action, action_type="qpos")
                    step_count = int(rec_step["step_count"])
                    success = bool(rec_step["success"])
                    done = bool(rec_step["done"])
                    recovery_frames += 1

                    if record_frames:
                        attempt_frame_indices.append(len(frames))
                        frames.append(
                            _make_record_frame(
                                obs_images=obs_images,
                                obs_state=obs_state,
                                executed_action=rec_action,
                                policy_action=rec_action,
                                task=main_task_text,
                                is_intervention=0.0,
                                is_recoverypolicy=1.0,
                                recovery_attempt_id=attempt_id,
                                is_recovery_success=-1,
                                recovery_language_id=rec_lang_id,
                                recovery_language=rec_lang,
                                collector_policy_id=recovery_policy.name,
                            )
                        )

                    obs_images, obs_state = _decode_server_obs(rec_step["obs"])
                    if success:
                        attempt_succeeded = True
                        break

                outcome_flag = 1 if attempt_succeeded else 0
                for f_idx in attempt_frame_indices:
                    frames[f_idx]["complementary_info.is_recovery_success"] = np.array([outcome_flag], dtype=np.int64)

                if attempt_succeeded:
                    recovery_successes += 1
                    recovered_by_policy = True
                    logging.info("[seed=%d] Recovery attempt #%d SUCCEEDED.", seed, attempt_id)
                    break
                logging.info("[seed=%d] Recovery attempt #%d FAILED.", seed, attempt_id)

            if recovered_by_policy or done:
                break

            # In eval_joint (G4), NO Oracle fallback is allowed. Return control to base policy.
            if not use_oracle:
                base_policy.reset()
                client.reset_monitor_baseline()
                continue

        # ---- Branch B: Oracle Takeover (collect_recovery / g2 / g3 fallback) ----
        if use_oracle and not done:
            oracle_takeovers += 1
            oracle_out = client.oracle_takeover(save_freq=oracle_save_freq)
            transitions = oracle_out.get("transitions", [])
            for tr in transitions:
                tr_images, tr_state = _decode_server_obs(tr["obs"])
                tr_action = np.asarray(tr["action"], dtype=np.float32).reshape(-1)
                oracle_frames += 1
                if record_frames:
                    frames.append(
                        _make_record_frame(
                            obs_images=tr_images,
                            obs_state=tr_state,
                            executed_action=tr_action,
                            policy_action=tr_action,
                            task=main_task_text,
                            is_intervention=1.0,
                            is_recoverypolicy=0.0,
                            recovery_attempt_id=0,
                            is_recovery_success=-1,
                            recovery_language_id=rec_lang_id,
                            recovery_language=rec_lang,
                            collector_policy_id="robotwin_oracle",
                        )
                    )
            success = bool(oracle_out.get("success", False))
            step_count = int(oracle_out.get("step_count", step_count + len(transitions)))
            done = True
            logging.info(
                "[seed=%d] Oracle takeover finished: success=%s transitions=%d",
                seed,
                success,
                len(transitions),
            )
            break

    metrics = {
        "mode": mode,
        "seed": int(seed),
        "success": bool(success),
        "episode_len": int(step_count),
        "step_limit": int(step_limit),
        "total_frames": int(len(frames) if record_frames else step_count),
        "oracle_takeovers": int(oracle_takeovers),
        "oracle_frames": int(oracle_frames),
        "recovery_attempts": int(recovery_attempts),
        "recovery_successes": int(recovery_successes),
        "recovery_frames": int(recovery_frames),
        "trigger_reasons": trigger_reasons,
    }
    return frames, metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="RoboTwin 2.0 Rollout Collector & Evaluator for Evo-RL")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["collect_recovery", "g2", "g3", "eval_single", "eval_joint"],
    )
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:18090")
    parser.add_argument("--task-name", type=str, default="place_empty_cup")
    parser.add_argument("--task-config", type=str, default="demo_clean")
    parser.add_argument("--task-text", type=str, default="Place the empty cup on the coaster.")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--num-episodes", type=int, required=True)
    parser.add_argument("--policy-path", type=str, required=True)
    parser.add_argument("--recovery-policy-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--acp-enable", action="store_true")
    parser.add_argument("--acp-use-cfg", action="store_true")
    parser.add_argument("--acp-cfg-beta", type=float, default=1.0)
    parser.add_argument("--recovery-attempt-steps", type=int, default=150)
    parser.add_argument("--recovery-max-replans", type=int, default=1)
    parser.add_argument("--oracle-save-freq", type=int, default=15)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--output-root", type=Path, default=None, help="LeRobot v3 output dir (for recording modes)")
    parser.add_argument("--repo-id", type=str, default=None)
    parser.add_argument("--metrics-path", type=Path, required=True, help="Output JSONL path for per-episode metrics")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    record_frames = args.mode in {"collect_recovery", "g2", "g3"}
    if record_frames and (args.output_root is None or args.repo_id is None):
        raise ValueError(f"Mode '{args.mode}' requires --output-root and --repo-id.")

    client = RoboTwinHTTPClient(args.server_url)
    health = client.health()
    logging.info("Connected to RoboTwin server: %s", health)

    acp_cfg = ACPInferenceConfig(
        enable=bool(args.acp_enable),
        use_cfg=bool(args.acp_use_cfg),
        cfg_beta=float(args.acp_cfg_beta),
    )
    base_policy = LoadedPolicyBundle(args.policy_path, device=args.device, acp=acp_cfg)
    recovery_policy = (
        LoadedPolicyBundle(args.recovery_policy_path, device=args.device, acp=ACPInferenceConfig())
        if args.recovery_policy_path
        else None
    )

    dataset: LeRobotDataset | None = None
    args.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    if args.metrics_path.exists() and args.overwrite:
        args.metrics_path.unlink()

    seeds = [args.seed_start + i for i in range(args.num_episodes)]
    all_metrics: list[dict[str, Any]] = []

    for idx, seed in enumerate(seeds):
        frames, metrics = run_episode(
            client=client,
            mode=args.mode,
            task_name=args.task_name,
            task_config=args.task_config,
            main_task_text=args.task_text,
            seed=seed,
            base_policy=base_policy,
            recovery_policy=recovery_policy,
            recovery_attempt_steps=args.recovery_attempt_steps,
            recovery_max_replans=args.recovery_max_replans,
            oracle_save_freq=args.oracle_save_freq,
            record_frames=record_frames,
        )
        all_metrics.append(metrics)

        with open(args.metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(metrics, ensure_ascii=False) + "\n")

        if record_frames and frames:
            if dataset is None:
                assert args.output_root is not None and args.repo_id is not None
                if args.output_root.exists():
                    if not args.overwrite:
                        raise FileExistsError(f"{args.output_root} already exists (pass --overwrite).")
                    shutil.rmtree(args.output_root)
                image_shapes = {
                    k: tuple(int(d) for d in frames[0][k].shape)
                    for k in CAMERA_TO_LR_KEY.values()
                    if k in frames[0]
                }
                dataset = LeRobotDataset.create(
                    repo_id=args.repo_id,
                    fps=int(args.fps),
                    root=args.output_root,
                    robot_type="aloha_agilex",
                    features=build_robotwin_lerobot_features(image_shapes),
                    use_videos=True,
                )
            for fr in frames:
                dataset.add_frame(fr)
            ep_label = "success" if metrics["success"] else "failure"
            dataset.save_episode(extra_episode_metadata={"episode_success": ep_label})

        suc_so_far = sum(1 for m in all_metrics if m["success"])
        logging.info(
            "Progress %d/%d | seed=%d | success=%s | running_SR=%.1f%% | oracle_takeovers=%d",
            idx + 1,
            len(seeds),
            seed,
            metrics["success"],
            100.0 * suc_so_far / len(all_metrics),
            metrics["oracle_takeovers"],
        )

    if dataset is not None:
        dataset.finalize()
        logging.info("Saved LeRobot dataset -> %s", args.output_root)

    sr = 100.0 * sum(1 for m in all_metrics if m["success"]) / max(len(all_metrics), 1)
    logging.info("DONE mode=%s | episodes=%d | SR=%.2f%% | metrics=%s", args.mode, len(all_metrics), sr, args.metrics_path)


if __name__ == "__main__":
    main()
