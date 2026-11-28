#!/usr/bin/env python3
"""Online Grounded SAM 2 ring-on-peg verification worker and camera-free video replay.

Implements the static peg/base layout + online ring tracking geometry from
`Grounded-SAM-2/grounded_sam2_ring_on_peg_demo.py` over the same JSONL stdin/stdout
protocol used by `PlacementVerifier`.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np

RING_KEYWORDS = ("ring",)
PEG_KEYWORDS = ("peg", "cylinder", "post", "rod", "stick", "vertical")
BASE_KEYWORDS = ("base", "holder", "socket", "stand", "platform", "box", "block")


@dataclass(frozen=True)
class StaticLayout:
    """Fixed peg/base geometry segmented once per episode."""

    base_mask: np.ndarray
    base_bbox: np.ndarray
    peg_mask: np.ndarray
    peg_bbox: np.ndarray
    peg_center_x: float
    peg_top_y: float
    peg_width: float
    seat_y: float

    @property
    def exposed_peg_height(self) -> float:
        return max(1.0, self.seat_y - self.peg_top_y)

    def peg_center_at(self, y: float) -> float:
        """Estimate the peg axis x-coordinate at a pixel row."""
        rows, cols = np.nonzero(self.peg_mask)
        if rows.size < 10:
            return self.peg_center_x
        row_min = int(rows.min())
        row_max = int(rows.max())
        if row_max <= row_min:
            return self.peg_center_x
        row_centers = []
        for row in range(row_min, row_max + 1):
            cols_at_row = np.flatnonzero(self.peg_mask[row])
            if cols_at_row.size:
                row_centers.append((float(row), float(np.median(cols_at_row))))
        if len(row_centers) < 10:
            return self.peg_center_x
        sample_rows, sample_xs = np.asarray(row_centers, dtype=np.float64).T
        slope, intercept = np.polyfit(sample_rows, sample_xs, 1)
        extrapolated = slope * float(y) + intercept
        if not np.isfinite(extrapolated):
            return self.peg_center_x
        return float(extrapolated)


def mask_to_xyxy(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        return np.zeros(4, dtype=np.float32)
    return np.asarray([cols.min(), rows.min(), cols.max(), rows.max()], dtype=np.float32)


def bbox_center(bbox: np.ndarray) -> tuple[float, float]:
    return (
        float((bbox[0] + bbox[2]) * 0.5),
        float((bbox[1] + bbox[3]) * 0.5),
    )


def bbox_size(bbox: np.ndarray) -> tuple[float, float]:
    return (
        max(1.0, float(bbox[2] - bbox[0])),
        max(1.0, float(bbox[3] - bbox[1])),
    )


def label_matches(label: str, keywords: tuple[str, ...]) -> bool:
    normalized = label.lower().strip()
    return bool(normalized) and any(keyword in normalized for keyword in keywords)


def select_object_indices(
    labels: list[str],
    masks: np.ndarray,
    confidences: list[float],
) -> tuple[int, int, int]:
    """Select the ring, narrow vertical peg, and wide static base masks."""
    bboxes = np.stack([mask_to_xyxy(mask) for mask in masks], axis=0).astype(np.float32)
    scores = [float(value) for value in confidences]

    ring_candidates = [
        index for index, label in enumerate(labels) if label_matches(label, RING_KEYWORDS)
    ]
    base_candidates = [
        index for index, label in enumerate(labels) if label_matches(label, BASE_KEYWORDS)
    ]
    peg_candidates = [
        index for index, label in enumerate(labels) if label_matches(label, PEG_KEYWORDS)
    ]

    if not ring_candidates:
        raise RuntimeError(f"Could not find a ring detection in labels: {labels}")
    if not base_candidates:
        raise RuntimeError(f"Could not find the static base in labels: {labels}")

    ring_index = max(ring_candidates, key=lambda index: scores[index])
    base_index = max(base_candidates, key=lambda index: scores[index])
    base_bbox = bboxes[base_index]
    base_width, base_height = bbox_size(base_bbox)

    def peg_selection_score(index: int) -> float:
        bbox = bboxes[index]
        width, height = bbox_size(bbox)
        cx, cy = bbox_center(bbox)
        inside_base = (
            base_bbox[0] - 0.1 * base_width
            <= cx
            <= base_bbox[2] + 0.1 * base_width
            and base_bbox[1] - 0.5 * base_height
            <= cy
            <= base_bbox[3] + 0.1 * base_height
        )
        return (height / width if inside_base else 0.0) + 0.25 * scores[index]

    if not peg_candidates:
        peg_candidates = [
            index
            for index in range(len(labels))
            if index not in (ring_index, base_index)
            and bbox_size(bboxes[index])[1] / bbox_size(bboxes[index])[0] >= 2.0
        ]
    if not peg_candidates:
        raise RuntimeError(f"Could not find the vertical peg in labels: {labels}")

    peg_index = max(peg_candidates, key=peg_selection_score)
    if peg_index in (ring_index, base_index):
        raise RuntimeError(f"Selected peg overlaps ring/base roles. Labels: {labels}")
    return ring_index, peg_index, base_index


def build_static_layout(
    masks: np.ndarray,
    ring_index: int,
    peg_index: int,
    base_index: int,
) -> StaticLayout:
    """Derive peg axis, exposed height, and seating surface from static masks."""
    del ring_index
    base_mask = np.asarray(masks[base_index], dtype=bool)
    peg_mask = np.asarray(masks[peg_index], dtype=bool)
    base_bbox = mask_to_xyxy(base_mask)
    peg_bbox = mask_to_xyxy(peg_mask)
    if not base_mask.any() or not peg_mask.any():
        raise RuntimeError("Static peg/base segmentation produced an empty mask.")

    base_width, _ = bbox_size(base_bbox)
    rough_peg_width, _ = bbox_size(peg_bbox)
    if base_width < 1.5 * rough_peg_width:
        raise RuntimeError(
            "Selected base is not wider than the peg; Grounding/SAM likely merged both roles."
        )

    peg_x_rough = float(bbox_center(peg_bbox)[0])
    column_x1 = max(0, int(peg_x_rough - rough_peg_width))
    column_x2 = min(base_mask.shape[1], int(peg_x_rough + rough_peg_width) + 1)
    center_strip = base_mask[:, column_x1:column_x2]
    strip_rows = np.flatnonzero(center_strip.any(axis=1))
    seat_y = float(strip_rows.min()) if strip_rows.size else float(base_bbox[1])

    y_coords, x_coords = np.nonzero(
        peg_mask & (np.arange(peg_mask.shape[0])[:, None] < seat_y)
    )
    if x_coords.size < 10 or y_coords.size < 10:
        y_coords, x_coords = np.nonzero(peg_mask)
    if x_coords.size == 0:
        raise RuntimeError("Selected peg mask does not contain valid pixels.")

    peg_top_y = float(y_coords.min())
    if seat_y - peg_top_y < 8.0:
        raise RuntimeError("Detected static peg is too short.")

    peg_center_x = float(np.median(x_coords))
    peg_width = float(np.percentile(x_coords, 95) - np.percentile(x_coords, 5) + 1.0)
    return StaticLayout(
        base_mask=base_mask,
        base_bbox=base_bbox,
        peg_mask=peg_mask,
        peg_bbox=peg_bbox,
        peg_center_x=peg_center_x,
        peg_top_y=peg_top_y,
        peg_width=max(1.0, peg_width),
        seat_y=seat_y,
    )


def analyze_geometry(
    ring_bbox: np.ndarray,
    layout: StaticLayout,
    *,
    center_tolerance_px: float,
    min_depth: float,
    seat_tolerance_px: float,
    max_seat_clearance_px: float = 50.0,
) -> dict[str, float | bool | list[float]]:
    ring_cx, ring_cy = bbox_center(ring_bbox)
    peg_center_at_ring = layout.peg_center_at(ring_cy)
    horizontal_offset = abs(ring_cx - peg_center_at_ring)
    min_inserted_center_y = layout.peg_top_y + min_depth * layout.exposed_peg_height
    centered = horizontal_offset <= center_tolerance_px
    peg_inside_ring_bbox = bool(
        ring_bbox[0] <= peg_center_at_ring <= ring_bbox[2]
    )
    inserted = bool(
        centered
        and peg_inside_ring_bbox
        and ring_cy >= min_inserted_center_y
    )
    seat_clearance = float(ring_bbox[3] - layout.seat_y)
    seat_clearance_ok = bool(
        -seat_tolerance_px <= seat_clearance <= max_seat_clearance_px
    )
    seated = bool(inserted and seat_clearance_ok)
    return {
        "ring_bbox": [float(v) for v in ring_bbox],
        "ring_center": [ring_cx, ring_cy],
        "ring_bottom_y": float(ring_bbox[3]),
        "peg_center_x": layout.peg_center_x,
        "peg_center_at_ring": peg_center_at_ring,
        "peg_top_y": layout.peg_top_y,
        "peg_width": layout.peg_width,
        "seat_y": layout.seat_y,
        "horizontal_offset": horizontal_offset,
        "min_inserted_center_y": min_inserted_center_y,
        "seat_clearance": seat_clearance,
        "seat_clearance_ok": seat_clearance_ok,
        "peg_inside_ring_bbox": peg_inside_ring_bbox,
        "centered": centered,
        "inserted": inserted,
        "seated": seated,
    }


class StreamingMaskTracker:
    """Bounded-memory SAM 2 streaming mask tracker for online rollout frames."""

    def __init__(self, predictor, torch, device, min_mask_area=100, memory_frames=16):
        self.predictor = predictor
        self.torch = torch
        self.device = device
        self.min_mask_area = min_mask_area
        self.memory_frames = max(memory_frames, predictor.num_maskmem + 2)
        self.reset()

    def reset(self):
        self.state = None
        self.frame_index = -1
        self.last_shape = None

    def _context(self):
        return (
            self.torch.autocast("cuda", dtype=self.torch.bfloat16)
            if self.device.startswith("cuda")
            else nullcontext()
        )

    def seed(self, rgb, mask):
        if mask is None or np.count_nonzero(mask) < self.min_mask_area:
            return False
        self.reset()
        with self.torch.inference_mode(), self._context():
            self.state = self.predictor.init_state(offload_state_to_cpu=True)
            self.state["video_height"], self.state["video_width"] = rgb.shape[:2]
            self.frame_index = self.predictor.add_new_frame(self.state, rgb)
            self.predictor.add_new_mask(self.state, self.frame_index, 1, mask)
            self.predictor.infer_single_frame(self.state, self.frame_index)
        self.last_shape = rgb.shape
        return True

    def track(self, rgb):
        if self.state is None:
            return None
        if rgb.shape != self.last_shape:
            self.reset()
            return None
        with self.torch.inference_mode(), self._context():
            self.frame_index += 1
            image, height, width = self._frame_tensor(rgb)
            backbone = self.predictor.forward_image(image)
            self.state["num_frames"] = self.frame_index + 1
            self.state["cached_features"] = {self.frame_index: (image, backbone)}
            self.state["images"] = image
            _, _, logits = self.predictor.infer_single_frame(self.state, self.frame_index)
            output = self.state["output_dict"]["non_cond_frame_outputs"].get(self.frame_index)
            self._prune()
            if output is None or float(output["object_score_logits"].reshape(-1)[0]) <= 0:
                return None
            mask = logits[0, 0].detach().cpu().numpy() > 0
        return mask if mask.shape == (height, width) and mask.sum() >= self.min_mask_area else None

    def _frame_tensor(self, rgb):
        from sam2.utils.misc import process_stream_frame

        image, height, width = process_stream_frame(
            rgb, self.predictor.image_size, compute_device=self.state["device"]
        )
        return image.float().unsqueeze(0), height, width

    def _prune(self):
        cutoff = self.frame_index - self.memory_frames
        outputs = [self.state["output_dict"], *self.state["output_dict_per_obj"].values()]
        for output in outputs:
            for frame in list(output["non_cond_frame_outputs"]):
                if frame < cutoff:
                    del output["non_cond_frame_outputs"][frame]
        for frame in list(self.state["frames_already_tracked"]):
            if frame < cutoff:
                del self.state["frames_already_tracked"][frame]


class GroundedRingOnPeg:
    def __init__(self, config: dict):
        self.config = config
        root = Path(config["grounded_sam_root"]).expanduser().resolve()
        sys.path.insert(0, str(root))
        sys.path.insert(0, str(root / "grounding_dino"))
        import torch
        from PIL import Image
        import groundingdino.datasets.transforms as transforms
        from groundingdino.util.inference import load_model, predict
        from sam2.build_sam import build_sam2_video_predictor
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        self.image_class = Image
        self.predict = predict
        self.device = config.get("device", "cuda:0")
        self.transform = transforms.Compose([
            transforms.RandomResize([800], max_size=1333),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.grounding = load_model(
            str(root / config.get("dino_config", "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py")),
            str(root / config.get("dino_checkpoint", "gdino_checkpoints/groundingdino_swint_ogc.pth")),
            device=self.device,
        )
        video_model = build_sam2_video_predictor(
            config.get("sam_config", "configs/sam2.1/sam2.1_hiera_s.yaml"),
            str(root / config.get("sam_checkpoint", "checkpoints/sam2.1_hiera_small.pt")),
            device=self.device,
        )
        self.sam = SAM2ImagePredictor(video_model)
        self.tracker = StreamingMaskTracker(
            video_model,
            torch,
            self.device,
            min_mask_area=config.get("min_mask_area", 100),
        )
        self.source_query = str(config.get("source_query", "blue ring")).strip().rstrip(".")
        self.target_query = str(config.get("target_query", "white vertical peg")).strip().rstrip(".")
        self.base_query = str(config.get("base_query", "white rectangular base")).strip().rstrip(".")
        self.combined_prompt = f"{self.source_query}. {self.target_query}. {self.base_query}."
        self.center_tolerance_px = float(config.get("ring_center_tolerance_px", 10.0))
        self.min_depth = float(config.get("ring_min_depth", 0.20))
        self.seat_tolerance_px = float(config.get("ring_seat_tolerance_px", 8.0))
        self.max_seat_clearance_px = float(
            config.get("ring_max_seat_clearance_px", 50.0)
        )
        self.max_width_scale = float(config.get("ring_max_width_scale", 2.0))
        self.max_area_scale = float(config.get("ring_max_area_scale", 3.0))
        self.max_center_jump_scale = float(
            config.get("ring_track_max_center_jump_scale", 1.5)
        )
        self.track_min_iou = float(config.get("ring_track_min_iou", 0.10))
        self.max_aspect_change = float(
            config.get("ring_track_max_aspect_change", 1.75)
        )
        self.reacquire_max_prev_distance_scale = float(
            config.get("ring_reacquire_max_prev_distance_scale", 6.0)
        )
        self.reacquire_max_peg_distance_scale = float(
            config.get("ring_reacquire_max_peg_distance_scale", 4.0)
        )
        self.min_blue_fraction = float(config.get("ring_min_blue_fraction", 0.20))
        self.generation = None
        self.episode_id = None
        self.static_layout: StaticLayout | None = None
        self.ring_reference_width: float | None = None
        self.ring_reference_area: int | None = None
        self.previous_ring_mask: np.ndarray | None = None
        self.previous_ring_bbox: np.ndarray | None = None
        self.last_detection = float("-inf")
        self.debug_dir = Path(config["debug_dir"]).expanduser() if config.get("debug_dir") else None
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

    def _context(self):
        return (
            self.torch.autocast("cuda", dtype=self.torch.bfloat16)
            if self.device.startswith("cuda")
            else nullcontext()
        )

    def _detect_with_labels(self, tensor, caption: str):
        boxes, confidences, phrases = self.predict(
            model=self.grounding,
            image=tensor,
            caption=caption.lower().rstrip(". ") + ".",
            box_threshold=self.config.get("box_threshold", 0.20),
            text_threshold=self.config.get("text_threshold", 0.25),
            device=self.device,
        )
        candidates = []
        for index in confidences.argsort(descending=True):
            idx = int(index)
            box = boxes[idx].cpu().numpy()
            lower, upper = box[:2] - box[2:] / 2, box[:2] + box[2:] / 2
            duplicate = False
            for accepted, _, _ in candidates:
                overlap_lower = np.maximum(lower, accepted[:2] - accepted[2:] / 2)
                overlap_upper = np.minimum(upper, accepted[:2] + accepted[2:] / 2)
                intersection = np.maximum(0, overlap_upper - overlap_lower).prod()
                union = box[2:].prod() + accepted[2:].prod() - intersection
                if intersection / max(1e-8, union) >= 0.5:
                    duplicate = True
                    break
            if not duplicate:
                candidates.append((box, float(confidences[idx]), str(phrases[idx])))
        return candidates[:10]

    def _segment_candidates(self, detections, shape):
        height, width = shape[:2]
        min_area = int(self.config.get("min_mask_area", 100))
        masks_out = []
        labels_out = []
        scores_out = []
        for normalized, confidence, label in detections:
            center, size = normalized[:2] * [width, height], normalized[2:] * [width, height]
            xyxy = np.concatenate((center - size / 2, center + size / 2))
            with self._context():
                masks, sam_scores, _ = self.sam.predict(box=xyxy, multimask_output=False)
            mask = np.asarray(masks[0], dtype=bool)
            area = int(np.count_nonzero(mask))
            if min_area <= area < height * width * 0.6:
                masks_out.append(mask)
                labels_out.append(label)
                scores_out.append(confidence)
        return masks_out, labels_out, scores_out

    def _acquire_layout_and_ring(self, rgb):
        tensor, _ = self.transform(self.image_class.fromarray(rgb), None)
        detections = self._detect_with_labels(tensor, self.combined_prompt)
        if len(detections) < 3:
            return None, None, "reacquiring_layout"
        self.sam.set_image(rgb)
        masks_list, labels, scores = self._segment_candidates(detections, rgb.shape)
        if len(masks_list) < 3:
            return None, None, "reacquiring_layout"
        masks = np.stack(masks_list, axis=0)
        try:
            ring_index, peg_index, base_index = select_object_indices(labels, masks, scores)
            layout = build_static_layout(masks, ring_index, peg_index, base_index)
        except RuntimeError:
            return None, None, "reacquiring_layout"
        return layout, masks[ring_index], "detected"

    def _redetect_ring(self, rgb, tracked):
        tensor, _ = self.transform(self.image_class.fromarray(rgb), None)
        detections = self._detect_with_labels(tensor, self.source_query)
        if not detections:
            return tracked, "sam2_tracking" if tracked is not None else "reacquiring"
        self.sam.set_image(rgb)
        masks_list, _, scores = self._segment_candidates(detections, rgb.shape)
        if not masks_list:
            return tracked, "sam2_tracking" if tracked is not None else "reacquiring"

        reference_width = max(1.0, self.ring_reference_width or 1.0)
        candidates = []
        for mask, score in zip(masks_list, scores, strict=True):
            if not self._ring_mask_is_plausible(mask):
                continue
            blue_fraction = self._ring_blue_fraction(rgb, mask)
            if blue_fraction < self.min_blue_fraction:
                continue
            center = bbox_center(mask_to_xyxy(mask))
            peg_distance = (
                abs(center[0] - self.static_layout.peg_center_at(center[1]))
                if self.static_layout is not None
                else float("inf")
            )
            near_peg_vertically = (
                self.static_layout is not None
                and self.static_layout.peg_top_y - 2.0 * reference_width
                <= center[1]
                <= self.static_layout.seat_y + self.max_seat_clearance_px
            )
            near_peg = bool(
                np.isfinite(peg_distance)
                and peg_distance
                <= self.reacquire_max_peg_distance_scale * reference_width
                and near_peg_vertically
            )
            candidates.append(
                {
                    "mask": mask,
                    "score": float(score),
                    "center": center,
                    "blue_fraction": blue_fraction,
                    "near_peg": near_peg,
                    "peg_distance": peg_distance,
                }
            )
        target_candidates = [candidate for candidate in candidates if candidate["near_peg"]]
        if target_candidates:
            best = max(target_candidates, key=lambda candidate: candidate["score"])
            return best["mask"], "detected_target"

        if tracked is not None:
            matched = []
            for candidate in candidates:
                mask = candidate["mask"]
                score = candidate["score"]
                overlap = np.count_nonzero(mask & tracked) / max(1, np.count_nonzero(mask | tracked))
                if overlap >= 0.25:
                    matched.append((overlap, mask, score))
            if matched:
                best = max(matched, key=lambda item: item[0])
                return best[1], "detected_and_tracked"
            return tracked, "sam2_tracking"

        previous_center = (
            bbox_center(self.previous_ring_bbox)
            if self.previous_ring_bbox is not None
            else None
        )
        ranked_candidates = []
        for candidate in candidates:
            mask = candidate["mask"]
            score = candidate["score"]
            center = candidate["center"]
            prev_distance = (
                float(np.hypot(center[0] - previous_center[0], center[1] - previous_center[1]))
                if previous_center is not None
                else float("inf")
            )
            near_previous = (
                np.isfinite(prev_distance)
                and prev_distance
                <= self.reacquire_max_prev_distance_scale * reference_width
            )
            peg_distance = candidate["peg_distance"]
            near_peg = candidate["near_peg"]
            if previous_center is not None and not (near_previous or near_peg):
                continue
            location_distance = min(prev_distance, peg_distance)
            location_penalty = (
                location_distance / reference_width
                if np.isfinite(location_distance)
                else 0.0
            )
            ranking = float(score) - 0.08 * location_penalty
            ranked_candidates.append((ranking, mask, float(score)))
        if not ranked_candidates:
            return None, "candidate_rejected_location"
        _, best_mask, _ = max(ranked_candidates, key=lambda item: item[0])
        return best_mask, "detected_reacquired"

    def _set_ring_reference(self, mask: np.ndarray) -> None:
        bbox = mask_to_xyxy(mask)
        self.ring_reference_width = max(1.0, float(bbox[2] - bbox[0]))
        self.ring_reference_area = int(np.count_nonzero(mask))

    def _ring_mask_is_plausible(self, mask: np.ndarray | None) -> bool:
        if mask is None or not mask.any():
            return False
        if self.ring_reference_width is None or self.ring_reference_area is None:
            return True
        bbox = mask_to_xyxy(mask)
        width = max(1.0, float(bbox[2] - bbox[0]))
        area = int(np.count_nonzero(mask))
        return bool(
            width <= self.max_width_scale * self.ring_reference_width
            and area <= self.max_area_scale * self.ring_reference_area
        )

    def _ring_blue_fraction(self, rgb: np.ndarray, mask: np.ndarray) -> float:
        area = int(np.count_nonzero(mask))
        if area == 0:
            return 0.0
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        blue = (hue >= 85) & (hue <= 135) & (saturation >= 55) & (value >= 30)
        return float(np.count_nonzero(blue & mask) / area)

    def _ring_track_is_continuous(self, mask: np.ndarray) -> bool:
        if self.previous_ring_mask is None or self.previous_ring_bbox is None:
            return True
        bbox = mask_to_xyxy(mask)
        curr_cx, curr_cy = bbox_center(bbox)
        prev_cx, prev_cy = bbox_center(self.previous_ring_bbox)
        center_jump = float(np.hypot(curr_cx - prev_cx, curr_cy - prev_cy))
        union = np.count_nonzero(mask | self.previous_ring_mask)
        overlap = (
            np.count_nonzero(mask & self.previous_ring_mask) / max(1, union)
        )

        curr_w, curr_h = bbox_size(bbox)
        prev_w, prev_h = bbox_size(self.previous_ring_bbox)
        curr_aspect = max(curr_w / curr_h, curr_h / curr_w)
        prev_aspect = max(prev_w / prev_h, prev_h / prev_w)
        aspect_change = max(
            curr_aspect / max(1e-6, prev_aspect),
            prev_aspect / max(1e-6, curr_aspect),
        )
        jump_limit = self.max_center_jump_scale * max(
            1.0,
            self.ring_reference_width or prev_w,
        )
        mismatch_votes = (
            center_jump > jump_limit,
            overlap < self.track_min_iou,
            aspect_change > self.max_aspect_change,
        )
        return sum(mismatch_votes) < 2

    def _remember_ring_track(self, mask: np.ndarray) -> None:
        self.previous_ring_mask = np.array(mask, dtype=bool, copy=True)
        self.previous_ring_bbox = mask_to_xyxy(mask)

    def _reset_ring_track(self) -> None:
        self.previous_ring_mask = None
        self.previous_ring_bbox = None

    def _reset_ring_reference(self) -> None:
        self.ring_reference_width = None
        self.ring_reference_area = None

    def infer(self, rgb, *, generation, sample_id, timestamp, verify, preserve_target=False, episode_id=None):
        started = time.monotonic()
        if generation != self.generation:
            preserve = preserve_target and (episode_id is None or episode_id == self.episode_id)
            if not preserve:
                self.static_layout = None
                self._reset_ring_reference()
            self._reset_ring_track()
            self.tracker.reset()
            self.generation, self.episode_id = generation, episode_id
            self.last_detection = float("-inf")

        with self.torch.inference_mode():
            ring_mask = None
            source_status = "reacquiring"
            target_status = "episode_anchor" if self.static_layout is not None else "reacquiring"

            if self.static_layout is None:
                self.last_detection = timestamp
                layout, ring_mask, status = self._acquire_layout_and_ring(rgb)
                if layout is not None:
                    self.static_layout = layout
                    target_status = "detected"
                    if ring_mask is not None:
                        self._set_ring_reference(ring_mask)
                        self.tracker.seed(rgb, ring_mask)
                        source_status = "detected"
                else:
                    target_status = status
            else:
                ring_mask = self.tracker.track(rgb)
                if ring_mask is not None and not self._ring_mask_is_plausible(ring_mask):
                    ring_mask = None
                    self.tracker.reset()
                    source_status = "candidate_rejected_size"
                elif (
                    ring_mask is not None
                    and self._ring_blue_fraction(rgb, ring_mask)
                    < self.min_blue_fraction
                ):
                    ring_mask = None
                    self.tracker.reset()
                    source_status = "candidate_rejected_color"
                elif ring_mask is not None and not self._ring_track_is_continuous(ring_mask):
                    ring_mask = None
                    self.tracker.reset()
                    source_status = "candidate_rejected_identity"
                else:
                    source_status = "sam2_tracking" if ring_mask is not None else "reacquiring"
                if (
                    ring_mask is None
                    or timestamp - self.last_detection >= self.config.get("redetect_interval_s", 2.0)
                ):
                    self.last_detection = timestamp
                    candidate, candidate_status = self._redetect_ring(rgb, ring_mask)
                    candidate_is_valid = (
                        candidate is not None
                        and self._ring_mask_is_plausible(candidate)
                    )
                    if candidate_is_valid:
                        ring_mask = candidate
                        source_status = candidate_status
                        if candidate_status != "sam2_tracking":
                            self.tracker.seed(rgb, ring_mask)
                    elif ring_mask is not None:
                        source_status = "sam2_tracking_candidate_rejected"
                    else:
                        ring_mask = None
                        source_status = (
                            "candidate_rejected_size"
                            if candidate is not None
                            else "reacquiring"
                        )
        ring_blue_fraction = (
            self._ring_blue_fraction(rgb, ring_mask)
            if ring_mask is not None and ring_mask.any()
            else None
        )
        if ring_mask is not None and ring_mask.any():
            self._remember_ring_track(ring_mask)

        result = {
            "type": "placement",
            "decision_method": "ring_on_peg",
            "generation": generation,
            "sample_id": sample_id,
            "timestamp": timestamp,
            "verify": verify,
            "valid": False,
            "verdict": "reacquiring",
            "source_status": source_status,
            "target_status": target_status,
            "inference_s": time.monotonic() - started,
        }
        if self.static_layout is not None and ring_mask is not None and ring_mask.any():
            ring_bbox = mask_to_xyxy(ring_mask)
            geometry = analyze_geometry(
                ring_bbox,
                self.static_layout,
                center_tolerance_px=self.center_tolerance_px,
                min_depth=self.min_depth,
                seat_tolerance_px=self.seat_tolerance_px,
                max_seat_clearance_px=self.max_seat_clearance_px,
            )
            result.update(geometry)
            result.update(
                ring_reference_width_px=self.ring_reference_width,
                ring_reference_area_px=self.ring_reference_area,
                ring_blue_fraction=ring_blue_fraction,
            )
            result["valid"] = True
            result["verdict"] = "success" if geometry["seated"] else "fail"
        if self.debug_dir is not None:
            self._save_debug(rgb, ring_mask, result)
        return result

    def _save_debug(self, rgb, ring_mask, result):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.static_layout is not None:
            layout = self.static_layout
            for mask, color in ((layout.base_mask, (40, 200, 40)), (layout.peg_mask, (0, 210, 210))):
                overlay = image.copy()
                overlay[mask] = color
                image = cv2.addWeighted(image, 0.75, overlay, 0.25, 0)
            peg_x = int(round(layout.peg_center_x))
            peg_top = int(round(layout.peg_top_y))
            seat_y = int(round(layout.seat_y))
            cv2.line(image, (peg_x, peg_top), (peg_x, seat_y), (0, 255, 255), 2)
            cv2.line(
                image,
                (int(round(layout.base_bbox[0])), seat_y),
                (int(round(layout.base_bbox[2])), seat_y),
                (0, 255, 0),
                2,
            )
        if ring_mask is not None and ring_mask.any():
            overlay = image.copy()
            overlay[ring_mask] = (220, 120, 20)
            image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        if result.get("valid"):
            rcx, rcy = result["ring_center"]
            cv2.circle(image, (int(round(rcx)), int(round(rcy))), 5, (0, 255, 255), -1)
            label = (
                f"{result['verdict']} dx={result['horizontal_offset']:.1f}px "
                f"seat={result['seat_clearance']:.1f}px"
            )
        else:
            label = f"{result['verdict']} ({result['source_status']}/{result['target_status']})"
        cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        stem = self.debug_dir / f"g{result['generation']}_s{result['sample_id']:06d}"
        cv2.imwrite(str(stem.with_suffix(".jpg")), image)
        stem.with_suffix(".json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def decode_frame(value):
    shape = value["shape"]
    if (
        len(shape) != 3
        or shape[2] != 3
        or any(isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= 4096 for size in shape)
    ):
        raise ValueError("Invalid RGB image shape")
    data = base64.b64decode(value["data"], validate=True)
    if len(data) != int(np.prod(shape)):
        raise ValueError("RGB byte count does not match shape")
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)


def serve():
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    def reply(payload):
        protocol.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
        protocol.flush()

    try:
        model = GroundedRingOnPeg(json.loads(sys.stdin.readline()))
        reply({"type": "ready", "protocol_version": 2, "decision_method": "ring_on_peg"})
    except Exception as error:
        traceback.print_exc()
        reply({"type": "error", "error": f"{type(error).__name__}: {error}"})
        return
    for line in sys.stdin:
        try:
            job = json.loads(line)
            metadata = {key: job[key] for key in ("generation", "sample_id", "timestamp", "verify")}
            result = model.infer(
                decode_frame(job["frame"]),
                **metadata,
                preserve_target=job.get("preserve_target", False),
                episode_id=job.get("episode_id"),
            )
            reply(result)
        except Exception as error:
            traceback.print_exc()
            reply({"type": "error", "error": f"{type(error).__name__}: {error}"})
            return


def replay(args):
    path = Path(args.video).expanduser()
    if not path.is_file() or args.interval_s <= 0 or args.trigger_s < 0:
        raise ValueError("Replay requires a video file, positive interval and nonnegative trigger time")
    model = GroundedRingOnPeg(vars(args))
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        step = max(1, round(fps * args.interval_s))
        index = sample_id = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                sample_id += 1
                result = model.infer(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    generation=1,
                    sample_id=sample_id,
                    timestamp=index / fps,
                    verify=index / fps >= args.trigger_s,
                )
                print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
            index += 1
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", help="Replay an existing video; never opens a camera")
    parser.add_argument(
        "--grounded-sam-root",
        default=str(Path(__file__).resolve().parents[2] / "Grounded-SAM-2"),
    )
    parser.add_argument("--source-query", default="blue ring")
    parser.add_argument("--target-query", default="white vertical peg")
    parser.add_argument("--base-query", default="white rectangular base")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--interval-s", type=float, default=1.0)
    parser.add_argument("--trigger-s", type=float, default=10.0)
    parser.add_argument("--debug-dir", default="")
    parser.add_argument("--ring-center-tolerance-px", type=float, default=10.0)
    parser.add_argument("--ring-min-depth", type=float, default=0.20)
    parser.add_argument("--ring-seat-tolerance-px", type=float, default=8.0)
    parser.add_argument("--redetect-interval-s", type=float, default=2.0)
    args = parser.parse_args()
    if args.video:
        replay(args)
    else:
        serve()


if __name__ == "__main__":
    main()
