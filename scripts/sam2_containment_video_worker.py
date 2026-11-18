#!/usr/bin/env python3
"""Offline multi-object SAM 2 containment verifier for video files."""

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np


CONTAINMENT_CSV_FIELDS = [
    "frame_index",
    "source_frame_index",
    "time_s",
    "basket_visible",
    "basket_interior_area",
    "all_inside_raw",
    "object_id",
    "label",
    "mask_area",
    "containment_ratio",
    "centroid_x",
    "centroid_y",
    "inside",
    "valid",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--grounded-sam-root", required=True)
    parser.add_argument(
        "--object-prompt",
        default="apple. orange. tangerine. onion.",
    )
    parser.add_argument("--target-prompt", default="basket.")
    parser.add_argument(
        "--sam2-config",
        default="configs/sam2.1/sam2.1_hiera_l.yaml",
    )
    parser.add_argument(
        "--sam2-checkpoint",
        default="checkpoints/sam2.1_hiera_large.pt",
    )
    parser.add_argument(
        "--grounding-config",
        default="grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
    )
    parser.add_argument(
        "--grounding-checkpoint",
        default="gdino_checkpoints/groundingdino_swint_ogc.pth",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--nms-threshold", type=float, default=0.75)
    parser.add_argument("--min-box-area", type=float, default=100.0)
    parser.add_argument("--min-mask-area", type=int, default=100)
    parser.add_argument("--containment-threshold", type=float, default=0.60)
    parser.add_argument("--max-objects", type=int, default=20)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--snapshot-interval-s", type=float, default=5.0)
    return parser.parse_args()


def _boxes(
    *,
    predict,
    model,
    image_tensor,
    caption: str,
    args,
    box_convert,
    torch,
    shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    boxes_cxcywh, confidences, labels = predict(
        model=model,
        image=image_tensor,
        caption=caption,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device=args.device,
        remove_combined=True,
    )
    if boxes_cxcywh.numel() == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), []
    height, width = shape
    boxes = box_convert(
        boxes=boxes_cxcywh
        * torch.tensor([width, height, width, height], dtype=torch.float32),
        in_fmt="cxcywh",
        out_fmt="xyxy",
    ).numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = areas >= args.min_box_area
    return (
        boxes[keep],
        confidences.detach().cpu().numpy()[keep],
        [label for label, valid in zip(labels, keep.tolist()) if valid],
    )


def _global_nms(boxes, confidences, threshold, torch, nms):
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    keep = nms(
        torch.from_numpy(boxes).float(),
        torch.from_numpy(confidences).float(),
        threshold,
    )
    return keep.cpu().numpy().astype(np.int64)


def _extract_frames(video_path: Path, frame_dir: Path, stride: int):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if fps <= 0:
        raise ValueError(f"Invalid FPS: {video_path}")
    indices = []
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            path = frame_dir / f"{len(indices):05d}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise RuntimeError(f"Could not write frame: {path}")
            indices.append(index)
        index += 1
    capture.release()
    if not indices:
        raise RuntimeError("No video frames decoded.")
    return indices, fps


def _mask_from_logits(logits, torch) -> np.ndarray:
    mask = (logits > 0.0).detach().cpu().numpy()
    if mask.ndim == 3:
        mask = mask[0]
    return mask.astype(bool)


def _filled_basket_interior(basket_mask: np.ndarray, min_mask_area: int) -> np.ndarray:
    """Fill the external basket contour so containment includes the basket cavity."""
    if basket_mask is None:
        return np.zeros((0, 0), dtype=bool)
    source = np.ascontiguousarray(basket_mask.astype(np.uint8))
    if source.ndim != 2 or int(source.sum()) < min_mask_area:
        return np.zeros_like(source, dtype=bool)
    contours, _ = cv2.findContours(
        source,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return np.zeros_like(source, dtype=bool)
    areas = [float(cv2.contourArea(contour)) for contour in contours]
    largest = max(areas)
    if largest < min_mask_area:
        return np.zeros_like(source, dtype=bool)
    interior = np.zeros_like(source, dtype=np.uint8)
    for contour, area in zip(contours, areas):
        if area >= max(float(min_mask_area), largest * 0.20):
            cv2.drawContours(interior, [contour], -1, 1, thickness=cv2.FILLED)
    return interior.astype(bool)


def main() -> None:
    args = parse_args()
    if args.stride < 1:
        raise ValueError("--stride must be at least 1")
    if not 0 < args.containment_threshold <= 1:
        raise ValueError("--containment-threshold must be in (0, 1]")
    root = Path(args.grounded_sam_root).expanduser().resolve()
    video_path = Path(args.video).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "grounding_dino"))

    import torch
    from torchvision.ops import box_convert, nms
    from groundingdino.util.inference import load_image, load_model, predict
    from sam2.build_sam import build_sam2, build_sam2_video_predictor
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    started = time.time()
    frame_dir = Path(tempfile.mkdtemp(prefix="sam2-containment-frames-"))
    try:
        source_indices, fps = _extract_frames(video_path, frame_dir, args.stride)
        first_frame = cv2.imread(str(frame_dir / "00000.jpg"))
        if first_frame is None:
            raise RuntimeError("Could not decode the first frame.")
        rgb = cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
        image_source, image_tensor = load_image(str(frame_dir / "00000.jpg"))
        image_source = np.asarray(image_source)
        grounding = load_model(
            model_config_path=str(root / args.grounding_config),
            model_checkpoint_path=str(root / args.grounding_checkpoint),
            device=args.device,
        )
        fruit_boxes, fruit_conf, fruit_labels = _boxes(
            predict=predict,
            model=grounding,
            image_tensor=image_tensor,
            caption=args.object_prompt,
            args=args,
            box_convert=box_convert,
            torch=torch,
            shape=image_source.shape[:2],
        )
        target_boxes, target_conf, target_labels = _boxes(
            predict=predict,
            model=grounding,
            image_tensor=image_tensor,
            caption=args.target_prompt,
            args=args,
            box_convert=box_convert,
            torch=torch,
            shape=image_source.shape[:2],
        )
        fruit_keep = _global_nms(
            fruit_boxes,
            fruit_conf,
            args.nms_threshold,
            torch,
            nms,
        )[: args.max_objects]
        target_keep = _global_nms(
            target_boxes,
            target_conf,
            args.nms_threshold,
            torch,
            nms,
        )
        if len(fruit_keep) == 0:
            raise RuntimeError("No fruit instances detected on the prompt frame.")
        if len(target_keep) == 0:
            raise RuntimeError("No basket detected on the prompt frame.")
        basket_keep = int(target_keep[0])
        boxes = np.concatenate([fruit_boxes[fruit_keep], target_boxes[basket_keep][None]], axis=0)
        confidences = np.concatenate(
            [fruit_conf[fruit_keep], target_conf[basket_keep : basket_keep + 1]],
            axis=0,
        )
        labels = [fruit_labels[index] for index in fruit_keep] + [
            target_labels[basket_keep]
        ]
        object_count = len(fruit_keep)
        basket_obj_id = object_count + 1
        manifest = {
            "objects": [
                {
                    "object_id": index,
                    "label": label,
                    "confidence": round(float(confidences[index - 1]), 6),
                    "bbox_xyxy": [round(float(value), 2) for value in boxes[index - 1]],
                }
                for index, label in enumerate(labels, start=1)
            ],
            "expected_fruit_count": object_count,
            "basket_object_id": basket_obj_id,
        }
        (output_dir / "initial_detections.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False)
        )

        image_model = build_sam2(
            args.sam2_config,
            str(root / args.sam2_checkpoint),
            device=args.device,
        )
        video_model = build_sam2_video_predictor(
            args.sam2_config,
            str(root / args.sam2_checkpoint),
            device=args.device,
        )
        image_predictor = SAM2ImagePredictor(image_model)
        is_cuda = args.device.startswith("cuda")
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        autocast_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if is_cuda
            else torch.autocast("cpu", enabled=False)
        )
        jsonl_path = output_dir / "containment_frames.jsonl"
        csv_path = output_dir / "containment_frames.csv"
        snapshot_dir = output_dir / "snapshots"
        snapshot_dir.mkdir(exist_ok=True)
        with torch.inference_mode(), autocast_context:
            image_predictor.set_image(image_source)
            masks, _, _ = image_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes,
                multimask_output=False,
            )
            if masks.ndim == 4:
                masks = masks.squeeze(1)
            state = video_model.init_state(
                video_path=str(frame_dir),
                offload_video_to_cpu=True,
                async_loading_frames=False,
            )
            video_model.reset_state(state)
            for object_id, mask in enumerate(masks, start=1):
                video_model.add_new_mask(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=object_id,
                    mask=mask,
                )
            with (
                jsonl_path.open("w", encoding="utf-8") as jsonl,
                csv_path.open("w", newline="", encoding="utf-8") as csv_file,
            ):
                fields = CONTAINMENT_CSV_FIELDS
                writer = csv.DictWriter(csv_file, fieldnames=fields)
                writer.writeheader()
                for processed_index, (frame_index, object_ids, mask_logits) in enumerate(
                    video_model.propagate_in_video(state)
                ):
                    masks_by_id = {
                        int(object_id): _mask_from_logits(mask_logits[index], torch)
                        for index, object_id in enumerate(object_ids)
                    }
                    basket_mask = masks_by_id.get(basket_obj_id)
                    basket_visible = (
                        basket_mask is not None
                        and int(basket_mask.sum()) >= args.min_mask_area
                    )
                    basket_interior = (
                        _filled_basket_interior(basket_mask, args.min_mask_area)
                        if basket_visible
                        else None
                    )
                    interior_visible = (
                        basket_interior is not None
                        and int(basket_interior.sum()) >= args.min_mask_area
                    )
                    objects = []
                    for object_id in range(1, object_count + 1):
                        mask = masks_by_id.get(object_id)
                        area = 0 if mask is None else int(mask.sum())
                        valid = interior_visible and area >= args.min_mask_area
                        overlap = 0.0
                        cx = cy = None
                        inside = False
                        if valid:
                            overlap = float((mask & basket_interior).sum()) / max(1, area)
                            rows, columns = np.nonzero(mask)
                            cx = float(columns.mean())
                            cy = float(rows.mean())
                            center_inside = bool(
                                basket_interior[
                                    min(max(int(round(cy)), 0), basket_interior.shape[0] - 1),
                                    min(max(int(round(cx)), 0), basket_interior.shape[1] - 1),
                                ]
                            )
                            inside = (
                                overlap >= args.containment_threshold
                                and center_inside
                            )
                        objects.append(
                            {
                                "object_id": object_id,
                                "label": labels[object_id - 1],
                                "mask_area": area,
                                "containment_ratio": round(overlap, 6),
                                "centroid_x": None if cx is None else round(cx, 3),
                                "centroid_y": None if cy is None else round(cy, 3),
                                "inside": inside,
                                "valid": valid,
                            }
                        )
                    all_inside = interior_visible and all(
                        item["valid"] and item["inside"] for item in objects
                    )
                    source_index = source_indices[frame_index]
                    video_time_s = source_index / fps
                    payload = {
                        "frame_index": processed_index,
                        "source_frame_index": source_index,
                        "time_s": round(video_time_s, 6),
                        "basket_visible": basket_visible,
                        "basket_interior_area": int(basket_interior.sum()),
                        "all_inside_raw": all_inside,
                        "objects": objects,
                    }
                    jsonl.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    jsonl.flush()
                    for item in objects:
                        writer.writerow(
                            {
                                "frame_index": processed_index,
                                "source_frame_index": source_index,
                                "time_s": payload["time_s"],
                                "basket_visible": basket_visible,
                                "basket_interior_area": int(basket_interior.sum()),
                                "all_inside_raw": all_inside,
                                **item,
                            }
                        )
                    if (
                        args.snapshot_interval_s > 0
                        and video_time_s
                        >= len(list(snapshot_dir.glob("*.jpg"))) * args.snapshot_interval_s
                    ):
                        annotated = cv2.imread(str(frame_dir / f"{frame_index:05d}.jpg"))
                        if annotated is None:
                            continue
                        if basket_mask is not None:
                            contours, _ = cv2.findContours(
                                basket_mask.astype(np.uint8),
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE,
                            )
                            cv2.drawContours(annotated, contours, -1, (255, 180, 0), 1)
                        if basket_interior is not None:
                            contours, _ = cv2.findContours(
                                basket_interior.astype(np.uint8),
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE,
                            )
                            cv2.drawContours(annotated, contours, -1, (0, 210, 0), 2)
                        for item in objects:
                            mask = masks_by_id.get(item["object_id"])
                            if mask is None or not item["valid"]:
                                continue
                            contours, _ = cv2.findContours(
                                mask.astype(np.uint8),
                                cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE,
                            )
                            color = (0, 210, 0) if item["inside"] else (0, 0, 255)
                            cv2.drawContours(annotated, contours, -1, color, 2)
                        cv2.putText(
                            annotated,
                            f"t={video_time_s:.2f}s all_inside={all_inside}",
                            (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.imwrite(
                            str(snapshot_dir / f"frame_{source_index:06d}.jpg"),
                            annotated,
                        )
        summary = {
            "video": str(video_path),
            "fps": fps,
            "stride": args.stride,
            "duration_s": source_indices[-1] / fps,
            "containment_threshold": args.containment_threshold,
            "expected_fruit_count": object_count,
            "basket_object_id": basket_obj_id,
            "initial_detections": manifest,
            "frames_jsonl": str(jsonl_path),
            "frames_csv": str(csv_path),
            "snapshots": str(snapshot_dir),
            "runtime_s": round(time.time() - started, 3),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
