"""Track and count motorcycles crossing a line in test videos.

    python -m headprune.count_video
    python -m headprune.count_video --models DHS DHM --videos videos/Video1.mp4

For every model and video: frames are resized, every `frame_skip`-th frame is
tracked with ByteTrack, and a track is counted when its centre crosses the
horizontal line at `line_y_ratio` of the frame height, moving downwards.

Outputs: runs/video/<model>/<video>.mp4 (annotated, if save_video is true)
and runs/video/summary.csv.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

from .config import base_parser, load_config, resolve, runs_dir
from .counting import LineCounter


def draw_overlay(cv2, frame, avg_fps: float, count: int, line_y: int) -> None:
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (248, 73), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, f"AVG FPS : {avg_fps:.2f}", (16, 34), cv2.FONT_HERSHEY_PLAIN, 1.4, (0, 255, 0), 2)
    cv2.putText(frame, f"MTC IN  : {count}", (16, 60), cv2.FONT_HERSHEY_PLAIN, 1.4, (0, 200, 255), 2)
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (255, 255, 255), 2)


def process_video(weights: Path, video: Path, out_path: Path | None, vcfg: dict, device) -> dict:
    """Count line crossings in one video. Returns frames processed, avg FPS, count."""
    import cv2
    from ultralytics import YOLO

    # A fresh model per video, so tracker IDs do not carry over between videos.
    model = YOLO(str(weights))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")

    width, height = vcfg["resize"]
    skip = vcfg["frame_skip"]
    counter = LineCounter(line_y=int(height * vcfg["line_y_ratio"]))

    writer = None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps / skip, (width, height))

    frame_index = processed = 0
    fps_sum = avg_fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % skip:
                continue

            frame = cv2.resize(frame, (width, height))
            start = time.perf_counter()
            result = model.track(
                frame,
                persist=True,
                tracker=vcfg["tracker"],
                conf=vcfg["conf"],
                iou=vcfg["iou"],
                classes=vcfg.get("classes"),
                device=device,
                verbose=False,
            )[0]
            elapsed = time.perf_counter() - start

            # Average FPS = mean of per-frame 1/latency (tracking step only).
            processed += 1
            fps_sum += 1.0 / elapsed if elapsed > 0 else 0.0
            avg_fps = fps_sum / processed

            if writer is None:
                for track_id, box in _tracks(result):
                    counter.update(track_id, (box[1] + box[3]) // 2)
                continue

            annotated = result.plot(line_width=1)
            for track_id, (x1, y1, x2, y2) in _tracks(result):
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                counter.update(track_id, cy)
                cv2.circle(annotated, (cx, cy), 3, (255, 0, 0), -1)
                cv2.putText(annotated, f"#{track_id}", (x2, y2), cv2.FONT_HERSHEY_PLAIN, 1.0, (255, 255, 255), 1)
            draw_overlay(cv2, annotated, avg_fps, counter.count, counter.line_y)
            writer.write(annotated)
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return {"frames": processed, "avg_fps": round(avg_fps, 2), "count": counter.count}


def _tracks(result):
    """Yield (track_id, [x1, y1, x2, y2]) for every tracked box."""
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return
    ids = boxes.id.int().tolist()
    xyxy = boxes.xyxy.int().tolist()
    yield from zip(ids, xyxy)


def main() -> None:
    parser = base_parser(__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", help="model names to run (default: all)")
    parser.add_argument("--videos", nargs="+", help="video files (default: video.sources)")
    parser.add_argument("--device", help="override train.device, e.g. 0 or cpu")
    parser.add_argument("--no-save", action="store_true", help="do not write annotated videos")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vcfg = cfg["video"]
    device = args.device if args.device is not None else cfg["train"]["device"]
    models = vcfg.get("models") or cfg["evaluate"]["models"]
    names = args.models or list(models)
    videos = [resolve(v) for v in (args.videos or vcfg["sources"])]
    save = vcfg.get("save_video", True) and not args.no_save
    out_dir = runs_dir(cfg, "video")

    rows = []
    for name in names:
        weights = resolve(models[name])
        if not weights.is_file():
            print(f"[skip] {name}: {weights} not found")
            continue
        print(f"\n{'=' * 50}\n{name}\n{'=' * 50}")
        for video in videos:
            out_path = out_dir / name / f"{video.stem}.mp4" if save else None
            stats = process_video(weights, video, out_path, vcfg, device)
            print(f"  {video.name}: {stats['frames']} frames, {stats['avg_fps']} FPS, count {stats['count']}")
            rows.append([name, video.name, stats["frames"], stats["avg_fps"], stats["count"]])

    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "video", "frames", "avg_fps", "count"])
            writer.writerows(rows)
        print(f"\nSaved {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
