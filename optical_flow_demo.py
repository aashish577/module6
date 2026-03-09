#!/usr/bin/env python3
"""CSc 8830 Assignment 6 - Dense Optical Flow demo.

This script downloads the required videos if they are missing, computes dense
Farneback optical flow on the first 900 frames (approximately 30 seconds at
30 fps), saves HSV-colored visualization videos, extracts sample screenshots,
and runs the Part B validation pipeline.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import requests


@dataclass(frozen=True)
class VideoSpec:
    """Stores metadata for one assignment video."""

    label: str
    filename: str
    url: str
    flow_output_name: str
    sample_prefix: str


VIDEO_SPECS: Tuple[VideoSpec, ...] = (
    VideoSpec(
        label="Video 1 - slow traffic",
        filename="slow_traffic_small.mp4",
        url="https://www.bogotobogo.com/python/OpenCV_Python/images/mean_shift_tracking/slow_traffic_small.mp4",
        flow_output_name="optical_flow_video1.mp4",
        sample_prefix="video1",
    ),
    VideoSpec(
        label="Video 2 - pedestrians and cars",
        filename="people_walking_traffic.mp4",
        url="https://videos.pexels.com/video-files/5222540/5222540-uhd_2560_1440_30fps.mp4",
        flow_output_name="optical_flow_video2.mp4",
        sample_prefix="video2",
    ),
)


def ensure_directory(path: Path) -> None:
    """Create a directory if it does not already exist."""

    path.mkdir(parents=True, exist_ok=True)


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file from a URL with graceful error handling.

    Parameters
    ----------
    url:
        Direct download URL.
    destination:
        Local file path where the downloaded data should be saved.
    chunk_size:
        Size of each streamed chunk in bytes.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0 Safari/537.36"
        )
    }
    temp_path = destination.with_suffix(destination.suffix + ".part")

    try:
        print(f"[INFO] Downloading: {url}")
        with requests.get(url, headers=headers, stream=True, timeout=60) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("content-length", 0))
            downloaded = 0
            with open(temp_path, "wb") as file_handle:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    file_handle.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        percent = 100.0 * downloaded / total_bytes
                        print(
                            f"\r[INFO] Download progress: {downloaded / (1024**2):.1f} MB / "
                            f"{total_bytes / (1024**2):.1f} MB ({percent:5.1f}%)",
                            end="",
                            flush=True,
                        )
        if total_bytes > 0:
            print()
        temp_path.replace(destination)
        print(f"[INFO] Saved to: {destination}")
    except Exception as exc:  # pragma: no cover - defensive branch for user machines
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download '{url}'. Please check your internet connection or "
            f"manually place the file at '{destination}'. Original error: {exc}"
        ) from exc


def resize_frame_keep_aspect(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Resize a frame while preserving the aspect ratio.

    The second video is 2560x1440, so resizing keeps the assignment runnable on
    ordinary laptops while still preserving the motion content.
    """

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def convert_flow_to_hsv_bgr(flow: np.ndarray) -> np.ndarray:
    """Convert a dense optical flow field to an HSV-color visualization.

    Hue encodes the flow direction and value encodes the normalized magnitude.
    The returned image is in BGR order for direct writing with OpenCV.
    """

    fx = flow[..., 0]
    fy = flow[..., 1]
    magnitude, angle = cv2.cartToPolar(fx, fy, angleInDegrees=True)

    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.uint8(angle / 2.0)  # OpenCV HSV hue range is [0, 180)
    hsv[..., 1] = 255

    # Percentile clipping produces a visually stable magnitude map even when a
    # few pixels have unusually large motion.
    upper = np.percentile(magnitude, 99.0)
    upper = max(upper, 1e-6)
    magnitude_clipped = np.clip(magnitude, 0.0, upper)
    hsv[..., 2] = cv2.normalize(magnitude_clipped, None, 0, 255, cv2.NORM_MINMAX)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def sample_indices(max_frames: int) -> List[int]:
    """Return representative frame indices for screenshot extraction."""

    candidates = [max_frames // 6, max_frames // 2, (5 * max_frames) // 6]
    return sorted({max(1, value) for value in candidates})


def process_video_dense_flow(
    video_path: Path,
    output_video_path: Path,
    sample_frames_dir: Path,
    sample_prefix: str,
    max_frames: int = 900,
    max_width: int = 960,
    display: bool = False,
) -> Dict[str, object]:
    """Compute dense Farneback optical flow and save the HSV visualization video.

    Parameters
    ----------
    video_path:
        Input MP4 path.
    output_video_path:
        Output MP4 path for the HSV flow visualization.
    sample_frames_dir:
        Directory where representative screenshots will be saved.
    sample_prefix:
        Prefix such as ``video1`` or ``video2`` used in filenames.
    max_frames:
        Maximum number of frames processed. The assignment asks for the first
        900 frames, which corresponds to approximately 30 seconds at 30 fps.
    max_width:
        Maximum processing width used for resizing large videos.
    display:
        If True, show a live preview window and allow ESC to stop early.
    """

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    input_fps = capture.get(cv2.CAP_PROP_FPS)
    output_fps = float(input_fps) if input_fps and input_fps > 0 else 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_to_process = max(2, min(max_frames, total_frames if total_frames > 0 else max_frames))

    ok, first_frame = capture.read()
    if not ok or first_frame is None:
        capture.release()
        raise RuntimeError(f"The first frame could not be read from {video_path}")

    first_frame = resize_frame_keep_aspect(first_frame, max_width=max_width)
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    frame_height, frame_width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, output_fps, (frame_width, frame_height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open output writer for {output_video_path}")

    save_points = sample_indices(frames_to_process)
    saved_screenshots: List[str] = []

    print(f"[INFO] Processing {video_path.name}: {frames_to_process} frames at up to {max_width}px width")
    if display:
        print("[INFO] Press ESC to quit the preview windows.")

    processed_pairs = 0
    try:
        while processed_pairs < frames_to_process - 1:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            frame = resize_frame_keep_aspect(frame, max_width=max_width)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                gray,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0,
            )
            flow_bgr = convert_flow_to_hsv_bgr(flow)
            writer.write(flow_bgr)

            one_based_index = processed_pairs + 1
            if one_based_index in save_points:
                screenshot_name = f"{sample_prefix}_flow_frame_{one_based_index:04d}.png"
                screenshot_path = sample_frames_dir / screenshot_name
                cv2.imwrite(str(screenshot_path), flow_bgr)
                saved_screenshots.append(screenshot_name)

            if display:
                cv2.imshow(f"Dense Optical Flow - {sample_prefix}", flow_bgr)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:  # ESC
                    print(f"[INFO] ESC pressed while processing {video_path.name}; stopping early.")
                    break

            prev_gray = gray
            processed_pairs += 1
            if processed_pairs % 30 == 0:
                print(f"[INFO] {video_path.name}: processed {processed_pairs}/{frames_to_process - 1} frame pairs")
    finally:
        capture.release()
        writer.release()
        if display:
            cv2.destroyAllWindows()

    print(f"[INFO] Saved dense flow visualization to: {output_video_path}")

    return {
        "video_name": video_path.name,
        "fps": output_fps,
        "processed_frame_pairs": processed_pairs,
        "total_input_frames": total_frames,
        "saved_screenshots": saved_screenshots,
        "output_path": str(output_video_path),
    }


def ensure_assignment_videos(project_root: Path) -> Dict[str, Path]:
    """Ensure that both required videos exist locally, downloading them if needed."""

    available_paths: Dict[str, Path] = {}
    for spec in VIDEO_SPECS:
        destination = project_root / spec.filename
        if destination.exists() and destination.stat().st_size > 0:
            print(f"[INFO] Found existing video: {destination.name}")
        else:
            download_file(spec.url, destination)
        available_paths[spec.filename] = destination
    return available_paths


def run_validation_pipeline(
    project_root: Path,
    frame_index: int,
    max_width: int,
    manual_clicks: bool,
) -> None:
    """Import and execute the Part B validation script."""

    try:
        from motion_tracking_validation import build_pdf_with_placeholders, run_validation_for_assignment

        run_validation_for_assignment(
            project_root=project_root,
            frame_index=frame_index,
            max_width=max_width,
            manual_clicks=manual_clicks,
        )
        print("[INFO] Part B validation completed successfully.")
    except Exception as exc:  # pragma: no cover - defensive branch for user machines
        print(f"[WARNING] Validation pipeline did not complete: {exc}")
        print("[WARNING] Rebuilding derivations.pdf with placeholders so the project remains complete.")
        try:
            from motion_tracking_validation import build_pdf_with_placeholders

            build_pdf_with_placeholders(project_root)
        except Exception:
            print("[WARNING] Placeholder PDF generation also failed.")
            traceback.print_exc()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="CSc 8830 Assignment 6 - dense optical flow demo")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the assignment root folder. Default: folder containing this script.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=900,
        help="Maximum number of frames processed per video. Default: 900.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=150,
        help="Starting frame index used for the Part B consecutive-frame validation. Default: 150.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="Maximum processing width used to resize large videos. Default: 960.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Show a live preview window while processing. Press ESC to quit early.",
    )
    parser.add_argument(
        "--manual-clicks",
        action="store_true",
        help=(
            "Enable manual point selection for Part B. If disabled, the script automatically "
            "selects strong corners using Shi-Tomasi detection."
        ),
    )
    return parser.parse_args()


def main() -> int:
    """Program entry point."""

    args = parse_args()
    project_root = args.project_root.resolve()
    outputs_dir = project_root / "outputs"
    sample_frames_dir = project_root / "sample_frames"

    ensure_directory(project_root)
    ensure_directory(outputs_dir)
    ensure_directory(sample_frames_dir)

    print("=" * 80)
    print("CSc 8830 Assignment 6 - Dense Optical Flow + Motion Tracking Validation")
    print("=" * 80)
    print(f"[INFO] Project root: {project_root}")
    print("[INFO] The script will attempt to download the assignment videos if they are missing.")
    print("[INFO] The script uses the first 900 frames by default and saves all artifacts automatically.")
    print("[INFO] Press ESC to quit the preview windows if --display is enabled.")

    try:
        ensure_assignment_videos(project_root)
    except Exception as exc:
        print(f"[ERROR] Video preparation failed: {exc}")
        return 1

    summaries: List[Dict[str, object]] = []
    for spec in VIDEO_SPECS:
        try:
            summary = process_video_dense_flow(
                video_path=project_root / spec.filename,
                output_video_path=outputs_dir / spec.flow_output_name,
                sample_frames_dir=sample_frames_dir,
                sample_prefix=spec.sample_prefix,
                max_frames=args.max_frames,
                max_width=args.max_width,
                display=args.display,
            )
            summaries.append(summary)
        except Exception as exc:
            print(f"[ERROR] Dense optical flow failed for {spec.filename}: {exc}")
            traceback.print_exc()

    run_validation_pipeline(
        project_root=project_root,
        frame_index=args.frame_index,
        max_width=args.max_width,
        manual_clicks=args.manual_clicks,
    )

    print("\n[INFO] Processing summary")
    print("-" * 80)
    for summary in summaries:
        print(
            f"{summary['video_name']}: {summary['processed_frame_pairs']} frame pairs processed, "
            f"output -> {summary['output_path']}"
        )
        screenshots = summary.get("saved_screenshots", [])
        if screenshots:
            print(f"  sample screenshots -> {', '.join(map(str, screenshots))}")

    if not summaries:
        print("[WARNING] No dense optical flow outputs were produced.")
        return 1

    print("\n[INFO] Finished. Check the outputs/ and sample_frames/ folders.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
