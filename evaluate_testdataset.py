#!/usr/bin/env python3
"""Independent image-plane evaluation of the annotated SmartDoc test videos."""
import argparse
import csv
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from document_perspective_correction import correct_perspective


POINT_NAMES = ("tl", "tr", "br", "bl")
DETAIL_FIELDS = (
    "background", "document_type", "video", "frame", "detection_status",
    "quality", "method", "image_iou", "corner_mean_px", "corner_max_px",
    "corner_ordered_mean_px", "corner_mean_pct_diagonal", "gt_area_ratio",
    "pred_area_ratio",
)
SUMMARY_FIELDS = (
    "background", "videos", "frames", "detections", "detection_rate_pct",
    "mean_image_iou", "median_image_iou", "success_iou_ge_0_5_pct",
    "missed", "false_positive_iou_lt_0_1", "mislocalized_iou_0_1_to_0_5",
    "mean_corner_error_px", "median_corner_error_px",
    "mean_ordered_corner_error_px",
)


def _positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def load_ground_truth(xml_path):
    """Return frame-indexed TL/TR/BR/BL coordinates; rejected frames map to None."""
    root = ET.parse(xml_path).getroot()
    frames = {}
    for frame in root.iter("frame"):
        index = int(frame.get("index"))
        if frame.get("rejected") == "true":
            frames[index] = None
            continue
        points = {point.get("name"): (float(point.get("x")), float(point.get("y")))
                  for point in frame.findall("point")}
        missing = set(POINT_NAMES) - points.keys()
        if missing:
            raise ValueError(f"{xml_path}: frame {index} is missing points {sorted(missing)}")
        quad = np.array([points[name] for name in POINT_NAMES], dtype="float32")
        contour = quad.reshape(-1, 1, 2)
        if not np.isfinite(quad).all() or len(np.unique(quad, axis=0)) != 4:
            raise ValueError(f"{xml_path}: frame {index} has invalid corner coordinates")
        if not cv2.isContourConvex(contour):
            raise ValueError(f"{xml_path}: frame {index} corners are not convex")
        frames[index] = quad
    return frames


def image_plane_iou(pred, gt):
    """Polygon IoU in image coordinates; this is not the official SmartDoc score."""
    pred_contour = np.asarray(pred, dtype="float32").reshape(-1, 1, 2)
    gt_contour = np.asarray(gt, dtype="float32").reshape(-1, 1, 2)
    if not cv2.isContourConvex(pred_contour) or not cv2.isContourConvex(gt_contour):
        raise ValueError("IoU requires convex predicted and ground-truth quadrilaterals")
    intersection, _ = cv2.intersectConvexConvex(pred_contour, gt_contour)
    union = cv2.contourArea(pred_contour) + cv2.contourArea(gt_contour) - intersection
    return float(intersection / union) if union > 0 else 0.0


def corner_distances(pred, gt):
    """Return vertex errors after cyclic alignment and in the raw point order."""
    raw = np.linalg.norm(pred - gt, axis=1)
    aligned = min(
        (np.linalg.norm(np.roll(points, shift, axis=0) - gt, axis=1)
         for points in (pred, pred[::-1]) for shift in range(4)),
        key=lambda distances: float(distances.mean()),
    )
    return aligned, raw


def _row(background, document_type, video, frame_index, gt, status,
         method="", iou=None, pred=None, frame_shape=None):
    gt_area = ""
    pred_area = ""
    mean_error = ""
    max_error = ""
    ordered_error = ""
    mean_error_pct = ""
    if gt is not None and frame_shape is not None:
        h, w = frame_shape[:2]
        gt_area = round(cv2.contourArea(gt.reshape(-1, 1, 2)) / (h * w), 6)
    if pred is not None and gt is not None and frame_shape is not None:
        h, w = frame_shape[:2]
        pred_area = round(cv2.contourArea(pred.reshape(-1, 1, 2)) / (h * w), 6)
        distances, ordered_distances = corner_distances(pred, gt)
        mean_error = round(float(distances.mean()), 3)
        max_error = round(float(distances.max()), 3)
        ordered_error = round(float(ordered_distances.mean()), 3)
        mean_error_pct = round(float(distances.mean() / np.hypot(h, w) * 100), 4)

    if status != "detected":
        quality = "missed"
    elif iou < 0.1:
        quality = "false_positive"
    elif iou < 0.5:
        quality = "mislocalized"
    else:
        quality = "overlap"
    return {
        "background": background,
        "document_type": document_type,
        "video": video,
        "frame": frame_index,
        "detection_status": status,
        "quality": quality,
        "method": method,
        "image_iou": "" if iou is None else round(float(iou), 6),
        "corner_mean_px": mean_error,
        "corner_max_px": max_error,
        "corner_ordered_mean_px": ordered_error,
        "corner_mean_pct_diagonal": mean_error_pct,
        "gt_area_ratio": gt_area,
        "pred_area_ratio": pred_area,
    }


def _record_example(examples, background, score, record, limit, keep_best):
    bucket = examples.setdefault(background, {"worst": [], "best": None})
    bucket["worst"].append((score, record))
    bucket["worst"].sort(key=lambda item: item[0])
    del bucket["worst"][limit:]
    if keep_best and (bucket["best"] is None or score > bucket["best"][0]):
        bucket["best"] = (score, record)


def _fit_height(image, height):
    scale = height / image.shape[0]
    width = max(1, int(round(image.shape[1] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def _comparison_image(record, result):
    frame = record["image"].copy()
    h, w = frame.shape[:2]
    points_gt = np.rint(record["gt"] * [960 / w, 540 / h]).astype("int32")
    left = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.polylines(left, [points_gt], True, (0, 255, 0), 3)
    for name, point in zip(POINT_NAMES, points_gt):
        cv2.circle(left, tuple(point), 6, (0, 255, 0), -1)
        cv2.putText(left, f"GT-{name}", tuple(point + [5, -5]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    if record["pred"] is not None:
        points_pred = np.rint(record["pred"] * [960 / w, 540 / h]).astype("int32")
        cv2.polylines(left, [points_pred], True, (0, 0, 255), 2)
        for name, point in zip(POINT_NAMES, points_pred):
            cv2.circle(left, tuple(point), 4, (0, 0, 255), -1)
            cv2.putText(left, f"P-{name}", tuple(point + [5, 14]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)

    if result["ok"]:
        right = _fit_height(result["warped"], 540)
    else:
        right = cv2.cvtColor(record["edges"], cv2.COLOR_GRAY2BGR)
        right = _fit_height(right, 540)
        cv2.putText(right, "Detection failed - edge map", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(left, record["label"], (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(right, "After: corrected perspective", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.hconcat([left, right])


def summarize(rows, video_counts):
    metric_rows = [row for row in rows if row["image_iou"] != ""]
    groups = [("GLOBAL", metric_rows)]
    groups.extend((background, [row for row in metric_rows
                                if row["background"] == background])
                  for background in sorted({row["background"] for row in metric_rows}))
    summaries = []
    for background, group in groups:
        if not group:
            continue
        ious = np.array([float(row["image_iou"]) for row in group])
        corners = [float(row["corner_mean_px"]) for row in group
                   if row["corner_mean_px"] != ""]
        ordered_corners = [float(row["corner_ordered_mean_px"]) for row in group
                           if row["corner_ordered_mean_px"] != ""]
        detected = sum(row["detection_status"] == "detected" for row in group)
        summaries.append({
            "background": background,
            "videos": video_counts.get(background, 0) if background != "GLOBAL"
                      else sum(video_counts.values()),
            "frames": len(group),
            "detections": detected,
            "detection_rate_pct": round(100 * detected / len(group), 2),
            "mean_image_iou": round(float(ious.mean()), 6),
            "median_image_iou": round(float(np.median(ious)), 6),
            "success_iou_ge_0_5_pct": round(100 * float(np.mean(ious >= 0.5)), 2),
            "missed": sum(row["quality"] == "missed" for row in group),
            "false_positive_iou_lt_0_1": sum(row["quality"] == "false_positive"
                                              for row in group),
            "mislocalized_iou_0_1_to_0_5": sum(row["quality"] == "mislocalized"
                                               for row in group),
            "mean_corner_error_px": round(float(np.mean(corners)), 3) if corners else "",
            "median_corner_error_px": round(float(np.median(corners)), 3) if corners else "",
            "mean_ordered_corner_error_px": round(float(np.mean(ordered_corners)), 3)
            if ordered_corners else "",
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="extracted testDataset root directory")
    parser.add_argument("-o", "--output", default="resultats_testdataset")
    parser.add_argument("--step", type=_positive_int, default=30,
                        help="evaluate every Nth frame (default: 30; use 1 for all frames)")
    parser.add_argument("--examples-per-background", type=_positive_int, default=3,
                        help="save this many worst cases and one best case per background")
    parser.add_argument("--moteur", choices=("v2", "v1"), default="v2", help="v1 : ancien détecteur")
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        parser.error(f"dataset directory does not exist: {args.dataset}")
    videos = []
    for background_dir in sorted(path for path in Path(args.dataset).glob("background*")
                                 if path.is_dir()):
        videos.extend((background_dir.name, path)
                      for path in sorted(background_dir.glob("*.avi")))
    if not videos:
        parser.error("no background*/**.avi videos found")

    os.makedirs(args.output, exist_ok=True)
    rows = []
    examples = {}
    video_counts = {}
    had_errors = False

    for background, video_path in videos:
        video_counts[background] = video_counts.get(background, 0) + 1
        video_name = video_path.name
        document_type = video_path.stem.rstrip("0123456789")
        gt_path = video_path.with_name(video_path.stem + ".gt.xml")
        if not gt_path.is_file():
            print(f"[ERROR] annotation missing: {gt_path}", file=sys.stderr)
            had_errors = True
            continue
        gt_frames = load_ground_truth(str(gt_path))
        expected = {index: quad for index, quad in gt_frames.items()
                    if (index - 1) % args.step == 0}

        cap = cv2.VideoCapture(str(video_path))
        read_frames = 0
        processed_frames = set()
        try:
            if not cap.isOpened():
                print(f"[ERROR] cannot open video: {video_path}", file=sys.stderr)
                had_errors = True
            else:
                frame_index = 0
                while True:
                    ok, image = cap.read()
                    if not ok:
                        break
                    frame_index += 1
                    read_frames += 1
                    if (frame_index - 1) % args.step:
                        continue
                    if frame_index not in gt_frames:
                        rows.append(_row(background, document_type, video_name,
                                         frame_index, None, "missing_annotation"))
                        had_errors = True
                        continue
                    gt = gt_frames[frame_index]
                    processed_frames.add(frame_index)
                    if gt is None:
                        rows.append(_row(background, document_type, video_name,
                                         frame_index, None, "ground_truth_rejected"))
                        continue

                    result = correct_perspective(image, args.moteur)
                    if result["ok"]:
                        scale_xy = np.array([
                            result["small"].shape[1] / image.shape[1],
                            result["small"].shape[0] / image.shape[0],
                        ], dtype="float32")
                        pred = result["quad"] / scale_xy
                        iou = image_plane_iou(pred, gt)
                        row = _row(background, document_type, video_name, frame_index,
                                   gt, "detected", result["method"], iou, pred=pred,
                                   frame_shape=image.shape)
                        example_record = {
                            "image": image.copy(), "gt": gt.copy(), "pred": pred.copy(),
                            "edges": result["edges"].copy(),
                            "label": f"{background} / {video_name} / frame {frame_index} / "
                                     f"image-IoU {iou:.3f}",
                        }
                    else:
                        pred = None
                        iou = 0.0
                        row = _row(background, document_type, video_name, frame_index,
                                   gt, "detection_failed", iou=0.0, frame_shape=image.shape)
                        example_record = {
                            "image": image.copy(), "gt": gt.copy(), "pred": None,
                            "edges": result["edges"].copy(),
                            "label": f"{background} / {video_name} / frame {frame_index} / "
                                     "detection failed",
                        }
                    rows.append(row)
                    _record_example(examples, background, iou, example_record,
                                    args.examples_per_background, result["ok"])
        finally:
            cap.release()

        if read_frames == 0:
            print(f"[ERROR] video contains no readable frames: {video_path}", file=sys.stderr)
            had_errors = True
        for index, gt in expected.items():
            if index in processed_frames:
                continue
            if gt is None:
                continue
            rows.append(_row(background, document_type, video_name, index, gt,
                             "frame_unreadable", iou=0.0))
            had_errors = True

    metric_rows = [row for row in rows if row["image_iou"] != ""]
    if not metric_rows:
        print("[ERROR] no annotated frames were evaluated", file=sys.stderr)
        return 1

    detail_path = os.path.join(args.output, "metriques_testdataset_par_frame.csv")
    with open(detail_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summaries = summarize(rows, video_counts)
    summary_path = os.path.join(args.output, "metriques_testdataset_resume.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summaries)

    examples_dir = os.path.join(args.output, "comparaisons")
    os.makedirs(examples_dir, exist_ok=True)
    for background, bucket in examples.items():
        records = [record for _, record in bucket["worst"]]
        if bucket["best"] is not None:
            records.append(bucket["best"][1])
        seen = set()
        for record in records:
            identity = record["label"]
            if identity in seen:
                continue
            seen.add(identity)
            result = correct_perspective(record["image"], args.moteur)
            panel = _comparison_image(record, result)
            filename = record["label"].replace(" / ", "_").replace(" ", "_")
            filename = filename.replace(":", "").replace(".", "_") + ".jpg"
            path = os.path.join(examples_dir, filename)
            if not cv2.imwrite(path, panel):
                raise OSError(f"failed to save comparison image: {path}")

    for summary in summaries:
        print(
            f"{summary['background']:12s} videos={summary['videos']:3d} "
            f"frames={summary['frames']:5d} detection={summary['detection_rate_pct']:5.1f}% "
            f"image-IoU={summary['mean_image_iou']:.4f} "
            f"succès(IoU>=0,5)={summary['success_iou_ge_0_5_pct']:5.1f}% "
            f"missed={summary['missed']:4d} false-positive={summary['false_positive_iou_lt_0_1']:4d} "
            f"mal-localisé={summary['mislocalized_iou_0_1_to_0_5']:4d}"
        )
    print(f"\nFrames mesurées : {len(metric_rows)} (pas={args.step})")
    print(f"CSV par frame   : {detail_path}")
    print(f"CSV résumé      : {summary_path}")
    print(f"Comparaisons    : {examples_dir}")
    return 1 if had_errors else 0


if __name__ == "__main__":
    sys.exit(main())
