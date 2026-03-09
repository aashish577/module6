#!/usr/bin/env python3
"""CSc 8830 Assignment 6 - Part B motion tracking validation.

This script extracts two consecutive frames from each required video, selects
4-5 feature points, computes a theoretical Lucas-Kanade optical-flow update
using bilinear interpolation, compares the prediction against a template-matched
reference location in the next frame, saves annotated images, and builds a PDF
report containing the derivations and validation tables.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import linalg


VIDEO_CONFIGS: Tuple[Tuple[str, str], ...] = (
    ("video1", "slow_traffic_small.mp4"),
    ("video2", "people_walking_traffic.mp4"),
)


def ensure_directory(path: Path) -> None:
    """Create a directory if it does not already exist."""

    path.mkdir(parents=True, exist_ok=True)


def resize_frame_keep_aspect(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Resize a frame while preserving aspect ratio."""

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_size = (int(round(width * scale)), int(round(height * scale)))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def read_consecutive_frames(video_path: Path, frame_index: int, max_width: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Read frame t and frame t+1 from a video.

    Returns
    -------
    frame_t, frame_t1, used_index
        The resized consecutive frames and the clamped frame index actually used.
    """

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 2:
        capture.release()
        raise RuntimeError(f"Video '{video_path}' does not contain enough frames.")

    used_index = int(np.clip(frame_index, 0, total_frames - 2))
    capture.set(cv2.CAP_PROP_POS_FRAMES, used_index)

    ok_t, frame_t = capture.read()
    ok_t1, frame_t1 = capture.read()
    capture.release()

    if not ok_t or frame_t is None or not ok_t1 or frame_t1 is None:
        raise RuntimeError(f"Failed to read consecutive frames from {video_path}")

    frame_t = resize_frame_keep_aspect(frame_t, max_width=max_width)
    frame_t1 = resize_frame_keep_aspect(frame_t1, max_width=max_width)
    return frame_t, frame_t1, used_index


def select_points_automatically(frame_gray: np.ndarray, max_points: int = 5) -> np.ndarray:
    """Select strong corners using Shi-Tomasi detection.

    This acts as an automatic fallback when manual clicking is not desired or a
    GUI is unavailable.
    """

    corners = cv2.goodFeaturesToTrack(
        frame_gray,
        maxCorners=25,
        qualityLevel=0.01,
        minDistance=12,
        blockSize=7,
        useHarrisDetector=False,
    )
    if corners is None or len(corners) == 0:
        raise RuntimeError("No strong feature points were found in the selected frame.")

    points = corners.reshape(-1, 2)[:max_points]
    return points.astype(np.float64)


def select_points_manually(frame_bgr: np.ndarray, max_points: int = 5) -> np.ndarray:
    """Allow the user to click 4-5 points in the frame.

    Controls
    --------
    Left click: add a point.
    Enter/Space: accept the selected points.
    Esc: cancel manual selection and fall back to automatic point detection.
    """

    window_name = "Manual point selection - click 4 to 5 points, then press Enter"
    selected: List[Tuple[float, float]] = []
    display = frame_bgr.copy()

    def redraw() -> None:
        nonlocal display
        display = frame_bgr.copy()
        for index, (x, y) in enumerate(selected, start=1):
            cv2.circle(display, (int(round(x)), int(round(y))), 5, (0, 255, 255), 2)
            cv2.putText(
                display,
                str(index),
                (int(round(x)) + 6, int(round(y)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            display,
            "Left click to add points | Enter/Space to accept | ESC to cancel",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    def on_mouse(event: int, x: int, y: int, flags: int, userdata: object) -> None:
        del flags, userdata
        if event == cv2.EVENT_LBUTTONDOWN and len(selected) < max_points:
            selected.append((float(x), float(y)))
            redraw()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    redraw()

    while True:
        cv2.imshow(window_name, display)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):  # Enter or Space
            break
        if key == 27:  # ESC
            selected.clear()
            break

    cv2.destroyWindow(window_name)

    if len(selected) < 4:
        raise RuntimeError("Manual selection cancelled or fewer than 4 points were chosen.")

    return np.asarray(selected[:max_points], dtype=np.float64)


def bilinear_interpolate(image: np.ndarray, x: float, y: float) -> float:
    """Sample a grayscale image at a sub-pixel location using bilinear interpolation."""

    height, width = image.shape[:2]
    x = float(np.clip(x, 0.0, width - 1.000001))
    y = float(np.clip(y, 0.0, height - 1.000001))

    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(x0 + 1, width - 1)
    y1 = min(y0 + 1, height - 1)

    dx = x - x0
    dy = y - y0

    top = (1.0 - dx) * image[y0, x0] + dx * image[y0, x1]
    bottom = (1.0 - dx) * image[y1, x0] + dx * image[y1, x1]
    return float((1.0 - dy) * top + dy * bottom)


def compute_gradients(image_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute spatial gradients using Sobel derivatives."""

    grad_x = cv2.Sobel(image_gray, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    grad_y = cv2.Sobel(image_gray, cv2.CV_64F, 0, 1, ksize=3) / 8.0
    return grad_x, grad_y


def iterative_lucas_kanade(
    frame_t_gray: np.ndarray,
    frame_t1_gray: np.ndarray,
    point: Sequence[float],
    window_radius: int = 4,
    max_iterations: int = 10,
    epsilon: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, float, bool]:
    """Estimate motion for one point using a hand-coded Lucas-Kanade update.

    The implementation follows the least-squares formulation over a local window.
    Bilinear interpolation is used whenever the warped point lands at sub-pixel
    coordinates in frame t+1.

    Returns
    -------
    predicted_point, flow_vector, condition_number, success
    """

    grad_x, grad_y = compute_gradients(frame_t_gray)
    p = np.asarray(point, dtype=np.float64)
    d = np.zeros(2, dtype=np.float64)

    height, width = frame_t_gray.shape[:2]
    valid_margin = window_radius + 2
    if not (valid_margin <= p[0] < width - valid_margin and valid_margin <= p[1] < height - valid_margin):
        return p.copy(), np.zeros(2, dtype=np.float64), float("inf"), False

    for _ in range(max_iterations):
        hessian = np.zeros((2, 2), dtype=np.float64)
        rhs = np.zeros(2, dtype=np.float64)
        valid_samples = 0

        for dy in range(-window_radius, window_radius + 1):
            for dx in range(-window_radius, window_radius + 1):
                x_t = p[0] + dx
                y_t = p[1] + dy
                x_t1 = x_t + d[0]
                y_t1 = y_t + d[1]

                if not (0.0 <= x_t < width - 1 and 0.0 <= y_t < height - 1):
                    continue
                if not (0.0 <= x_t1 < width - 1 and 0.0 <= y_t1 < height - 1):
                    continue

                intensity_t = bilinear_interpolate(frame_t_gray, x_t, y_t)
                intensity_t1 = bilinear_interpolate(frame_t1_gray, x_t1, y_t1)
                ix = bilinear_interpolate(grad_x, x_t, y_t)
                iy = bilinear_interpolate(grad_y, x_t, y_t)
                jacobian = np.array([ix, iy], dtype=np.float64)
                error = intensity_t - intensity_t1

                hessian += np.outer(jacobian, jacobian)
                rhs += jacobian * error
                valid_samples += 1

        if valid_samples < 9:
            return p.copy(), np.zeros(2, dtype=np.float64), float("inf"), False

        cond_value = float(np.linalg.cond(hessian)) if np.all(np.isfinite(hessian)) else float("inf")
        if not np.isfinite(cond_value) or cond_value > 1e6:
            return p.copy(), np.zeros(2, dtype=np.float64), cond_value, False

        delta, *_ = linalg.lstsq(hessian, rhs)
        delta = np.asarray(delta, dtype=np.float64)
        d += delta
        if np.linalg.norm(delta) < epsilon:
            return p + d, d.copy(), cond_value, True

    cond_value = float(np.linalg.cond(hessian)) if np.all(np.isfinite(hessian)) else float("inf")
    return p + d, d.copy(), cond_value, True


def template_match_reference(
    frame_t_gray: np.ndarray,
    frame_t1_gray: np.ndarray,
    point: Sequence[float],
    predicted_point: Sequence[float],
    template_radius: int = 6,
    search_radius: int = 18,
) -> Tuple[np.ndarray, float]:
    """Estimate a reference location in frame t+1 using local template matching.

    The template is centered at the selected point in frame t and searched for in
    a neighborhood around the predicted point in frame t+1.
    """

    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    xp = int(round(float(predicted_point[0])))
    yp = int(round(float(predicted_point[1])))

    height, width = frame_t_gray.shape[:2]
    tx0 = max(0, x - template_radius)
    ty0 = max(0, y - template_radius)
    tx1 = min(width, x + template_radius + 1)
    ty1 = min(height, y + template_radius + 1)

    template = frame_t_gray[ty0:ty1, tx0:tx1]
    if template.size == 0:
        return np.asarray(point, dtype=np.float64), float("nan")

    sx0 = max(0, xp - search_radius)
    sy0 = max(0, yp - search_radius)
    sx1 = min(width, xp + search_radius + 1)
    sy1 = min(height, yp + search_radius + 1)
    search_region = frame_t1_gray[sy0:sy1, sx0:sx1]

    if (
        search_region.shape[0] < template.shape[0]
        or search_region.shape[1] < template.shape[1]
        or search_region.size == 0
    ):
        return np.asarray(predicted_point, dtype=np.float64), float("nan")

    result = cv2.matchTemplate(search_region, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    best_x = sx0 + max_loc[0] + template.shape[1] / 2.0
    best_y = sy0 + max_loc[1] + template.shape[0] / 2.0
    return np.array([best_x, best_y], dtype=np.float64), float(max_val)


def draw_points_on_frame(frame_bgr: np.ndarray, points: np.ndarray, title: str) -> np.ndarray:
    """Draw selected feature points on frame t."""

    canvas = frame_bgr.copy()
    cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    for index, (x, y) in enumerate(points, start=1):
        center = (int(round(x)), int(round(y)))
        cv2.circle(canvas, center, 6, (0, 255, 255), 2)
        cv2.putText(
            canvas,
            f"P{index}",
            (center[0] + 8, center[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def draw_prediction_overlay(frame_bgr: np.ndarray, records: List[Dict[str, float]], title: str) -> np.ndarray:
    """Draw predicted versus reference points on frame t+1."""

    canvas = frame_bgr.copy()
    cv2.putText(canvas, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    for record in records:
        px = int(round(record["pred_x"]))
        py = int(round(record["pred_y"]))
        ax = int(round(record["actual_x"]))
        ay = int(round(record["actual_y"]))

        cv2.drawMarker(canvas, (px, py), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 2)
        cv2.circle(canvas, (ax, ay), 6, (0, 0, 255), 2)
        cv2.line(canvas, (px, py), (ax, ay), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"P{int(record['point_id'])}",
            (ax + 8, ay - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    legend_lines = [
        "Green X = theoretical LK prediction",
        "Red circle = template-matched reference",
        "Cyan segment = prediction error",
    ]
    for index, line in enumerate(legend_lines):
        cv2.putText(
            canvas,
            line,
            (12, 56 + 22 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def save_validation_table(csv_path: Path, records: List[Dict[str, float]]) -> None:
    """Save the validation numbers as a CSV table."""

    fieldnames = [
        "point_id",
        "x_t",
        "y_t",
        "u",
        "v",
        "pred_x",
        "pred_y",
        "actual_x",
        "actual_y",
        "pixel_error",
        "match_score",
        "condition_number",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({name: record.get(name, "") for name in fieldnames})


def validate_video_pair(
    video_label: str,
    video_path: Path,
    sample_frames_dir: Path,
    frame_index: int,
    max_width: int,
    manual_clicks: bool,
) -> Dict[str, object]:
    """Run the full Part B validation pipeline for a single video."""

    frame_t_bgr, frame_t1_bgr, used_index = read_consecutive_frames(video_path, frame_index=frame_index, max_width=max_width)
    frame_t_gray = cv2.cvtColor(frame_t_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    frame_t1_gray = cv2.cvtColor(frame_t1_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)

    if manual_clicks:
        try:
            points = select_points_manually(frame_t_bgr, max_points=5)
        except Exception as exc:
            print(f"[WARNING] Manual selection failed for {video_label}: {exc}")
            print("[WARNING] Falling back to automatic Shi-Tomasi point selection.")
            points = select_points_automatically(frame_t_gray.astype(np.uint8), max_points=5)
    else:
        points = select_points_automatically(frame_t_gray.astype(np.uint8), max_points=5)

    raw_t_path = sample_frames_dir / f"{video_label}_frame_t.png"
    raw_t1_path = sample_frames_dir / f"{video_label}_frame_t1.png"
    points_path = sample_frames_dir / f"{video_label}_frame_t_points.png"
    overlay_path = sample_frames_dir / f"{video_label}_frame_t1_predicted_vs_actual.png"
    csv_path = sample_frames_dir / f"{video_label}_validation_table.csv"

    cv2.imwrite(str(raw_t_path), frame_t_bgr)
    cv2.imwrite(str(raw_t1_path), frame_t1_bgr)

    records: List[Dict[str, float]] = []
    for point_id, point in enumerate(points, start=1):
        predicted_point, flow_vector, condition_number, success = iterative_lucas_kanade(
            frame_t_gray,
            frame_t1_gray,
            point=point,
            window_radius=4,
            max_iterations=12,
            epsilon=1e-3,
        )
        if not success:
            predicted_point = np.asarray(point, dtype=np.float64)
            flow_vector = np.zeros(2, dtype=np.float64)

        actual_point, match_score = template_match_reference(
            frame_t_gray.astype(np.uint8),
            frame_t1_gray.astype(np.uint8),
            point=point,
            predicted_point=predicted_point,
            template_radius=6,
            search_radius=18,
        )
        pixel_error = float(np.linalg.norm(predicted_point - actual_point))

        records.append(
            {
                "point_id": float(point_id),
                "x_t": float(point[0]),
                "y_t": float(point[1]),
                "u": float(flow_vector[0]),
                "v": float(flow_vector[1]),
                "pred_x": float(predicted_point[0]),
                "pred_y": float(predicted_point[1]),
                "actual_x": float(actual_point[0]),
                "actual_y": float(actual_point[1]),
                "pixel_error": pixel_error,
                "match_score": float(match_score),
                "condition_number": float(condition_number),
            }
        )

    points_canvas = draw_points_on_frame(
        frame_t_bgr,
        points,
        title=f"{video_label.upper()} - Frame t (index {used_index}) with selected points",
    )
    overlay_canvas = draw_prediction_overlay(
        frame_t1_bgr,
        records,
        title=f"{video_label.upper()} - Frame t+1 (index {used_index + 1}) predicted vs actual",
    )

    cv2.imwrite(str(points_path), points_canvas)
    cv2.imwrite(str(overlay_path), overlay_canvas)
    save_validation_table(csv_path, records)

    return {
        "video_label": video_label,
        "video_filename": video_path.name,
        "used_frame_index": used_index,
        "records": records,
        "raw_t_path": raw_t_path,
        "raw_t1_path": raw_t1_path,
        "points_path": points_path,
        "overlay_path": overlay_path,
        "csv_path": csv_path,
    }


def format_table_rows(records: List[Dict[str, float]]) -> str:
    """Convert validation records into LaTeX table rows."""

    rows = []
    for record in records:
        rows.append(
            textwrap.dedent(
                f"""
                {int(record['point_id'])} &
                ({record['x_t']:.1f}, {record['y_t']:.1f}) &
                ({record['pred_x']:.2f}, {record['pred_y']:.2f}) &
                ({record['actual_x']:.2f}, {record['actual_y']:.2f}) &
                ({record['u']:.3f}, {record['v']:.3f}) &
                {record['pixel_error']:.3f} \\
                """
            ).strip()
        )
    return "\n".join(rows) if rows else "1 & -- & -- & -- & -- & -- \\\\"


def latex_figure_block(image_path: Path, caption: str) -> str:
    """Return a LaTeX figure or a visible placeholder box if the image is absent."""

    if image_path.exists() and image_path.stat().st_size > 0:
        normalized = image_path.as_posix()
        return textwrap.dedent(
            f"""
            \\begin{{figure}}[H]
            \\centering
            \\includegraphics[width=0.92\\linewidth]{{{normalized}}}
            \\caption{{{caption}}}
            \\end{{figure}}
            """
        ).strip()

    return textwrap.dedent(
        f"""
        \\begin{{figure}}[H]
        \\centering
        \\fbox{{\\parbox[c][5cm][c]{{0.88\\linewidth}}{{\\centering Placeholder figure: {caption}\\\\Run \\texttt{{optical\_flow\_demo.py}} to generate this image automatically.}}}}
        \\caption{{{caption}}}
        \\end{{figure}}
        """
    ).strip()


def build_derivations_latex(project_root: Path, validation_results: Optional[List[Dict[str, object]]] = None) -> str:
    """Create the full LaTeX source for derivations.pdf."""

    validation_results = validation_results or []
    result_map = {entry["video_label"]: entry for entry in validation_results}

    def get_result(label: str) -> Dict[str, object]:
        return result_map.get(
            label,
            {
                "used_frame_index": "not generated",
                "records": [],
                "points_path": project_root / "sample_frames" / f"{label}_frame_t_points.png",
                "overlay_path": project_root / "sample_frames" / f"{label}_frame_t1_predicted_vs_actual.png",
            },
        )

    video1 = get_result("video1")
    video2 = get_result("video2")

    v1_rows = format_table_rows(video1["records"])
    v2_rows = format_table_rows(video2["records"])

    video1_points_block = latex_figure_block(Path(video1["points_path"]), "Video 1, frame t with 4-5 selected feature points.")
    video1_overlay_block = latex_figure_block(Path(video1["overlay_path"]), "Video 1, frame t+1 with theoretical prediction (green) and reference location (red).")
    video2_points_block = latex_figure_block(Path(video2["points_path"]), "Video 2, frame t with 4-5 selected feature points.")
    video2_overlay_block = latex_figure_block(Path(video2["overlay_path"]), "Video 2, frame t+1 with theoretical prediction (green) and reference location (red).")

    latex = rf"""
\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath, amssymb, bm}}
\usepackage{{booktabs, array, longtable, multirow}}
\usepackage{{graphicx, float, hyperref, xcolor}}
\usepackage{{enumitem}}
\usepackage{{caption}}
\usepackage{{fancyhdr}}
\usepackage{{titlesec}}
\usepackage{{setspace}}
\usepackage{{ragged2e}}
\usepackage{{parskip}}
\pagestyle{{fancy}}
\fancyhf{{}}
\lhead{{CSc 8830 Computer Vision - Assignment 6}}
\rhead{{Optical Flow}}
\cfoot{{\thepage}}
\setstretch{{1.05}}
\titleformat{{\section}}{{\large\bfseries\color{{blue!60!black}}}}{{\thesection}}{{0.5em}}{{}}
\titleformat{{\subsection}}{{\normalsize\bfseries}}{{\thesubsection}}{{0.5em}}{{}}

\begin{{document}}

\begin{{titlepage}}
    \centering
    {{\Huge\bfseries CSc 8830 Computer Vision Assignment 6 \par}}
    \vspace{{0.5cm}}
    {{\Large Dense Optical Flow and Motion Tracking Validation \par}}
    \vspace{{1.0cm}}
    {{\large Student: Aashish \par}}
    \vspace{{0.25cm}}
    {{\large Course: CSc 8830 Computer Vision \par}}
    \vspace{{0.25cm}}
    {{\large Deliverable: Derivations, theory, validation procedure, and report-ready figures \par}}
    \vfill
    \begin{{minipage}}{{0.92\linewidth}}
    \small
    This PDF is paired with the Python scripts in the assignment folder. The report derives the optical flow equations from first principles, explains the Lucas-Kanade least-squares formulation for sparse tracking, derives bilinear interpolation for sub-pixel intensity sampling, and summarizes the frame-to-frame validation workflow applied to the two required videos. When the scripts are executed, the placeholder figures in this PDF are automatically replaced with generated screenshots and annotated validation images.
    \end{{minipage}}
    \vfill
    {{\large \today \par}}
\end{{titlepage}}

\section{{Part A: Dense optical flow with Farneback}}
Dense optical flow assigns a 2D motion vector $(u,v)$ to nearly every image pixel between two consecutive frames. In this assignment, the dense flow field is estimated with the Farneback method and visualized using the HSV color model, where the hue encodes direction and the value channel encodes motion magnitude. This representation is especially useful for traffic videos because it makes coherent motion patterns visually obvious: cars traveling in the same direction appear in similar hues, pedestrians moving against vehicle traffic often receive different hues, and faster motion tends to appear brighter.

From the resulting videos, the following information can be inferred.
\begin{{itemize}}[leftmargin=1.5em]
    \item \textbf{{Motion direction:}} The hue changes with the angle of the flow vector, so horizontal, vertical, and diagonal motion separate naturally.
    \item \textbf{{Relative speed:}} Brighter pixels correspond to larger flow magnitudes, which helps distinguish fast-moving vehicles from slower pedestrians.
    \item \textbf{{Object boundaries:}} Motion discontinuities often align with object outlines, enabling coarse motion-based segmentation.
    \item \textbf{{Camera motion versus object motion:}} If most pixels share a common direction, that suggests global camera motion. If the background is stable while objects move locally, the scene is dominated by object motion.
    \item \textbf{{Occlusion and interaction patterns:}} Areas with inconsistent or noisy flow often occur near occlusions, reflections, or fine textureless regions.
    \item \textbf{{Motion segmentation potential:}} Clusters of similar flow vectors can serve as a first step toward separating cars, pedestrians, and static background regions.
\end{{itemize}}

The main script also saves representative screenshots from the flow videos into \texttt{{sample\_frames/}} so the README and this PDF can include concrete visual evidence after a single run.

\section{{Part B.1: Derivation of the optical flow constraint equation}}
Let the image intensity be written as $I(x,y,t)$. The key brightness constancy assumption states that the brightness of the same physical point remains approximately constant while that point moves from one frame to the next. If the point moves by $(dx,dy)$ over a small time interval $dt$, then
\begin{{equation}}
I(x,y,t) = I(x+dx, y+dy, t+dt).
\end{{equation}}

Now expand the right-hand side by the first-order Taylor approximation around $(x,y,t)$:
\begin{{align}}
I(x+dx, y+dy, t+dt) &\approx I(x,y,t) + \frac{{\partial I}}{{\partial x}} dx + \frac{{\partial I}}{{\partial y}} dy + \frac{{\partial I}}{{\partial t}} dt.
\end{{align}}

Substitute this approximation into the brightness constancy equation and cancel $I(x,y,t)$ on both sides:
\begin{{equation}}
\frac{{\partial I}}{{\partial x}} dx + \frac{{\partial I}}{{\partial y}} dy + \frac{{\partial I}}{{\partial t}} dt = 0.
\end{{equation}}

Divide through by $dt$ and define the image velocities
\begin{{equation}}
u = \frac{{dx}}{{dt}}, \qquad v = \frac{{dy}}{{dt}}, \qquad I_x = \frac{{\partial I}}{{\partial x}}, \qquad I_y = \frac{{\partial I}}{{\partial y}}, \qquad I_t = \frac{{\partial I}}{{\partial t}}.
\end{{equation}}
This yields the optical flow constraint equation
\begin{{equation}}
I_x u + I_y v + I_t = 0.
\end{{equation}}

This is one scalar equation with two unknowns, so a single pixel does not determine $(u,v)$ uniquely. This ambiguity is the classical aperture problem.

\section{{Part B.2: Lucas-Kanade least-squares formulation for sparse tracking}}
To obtain a solvable system, Lucas and Kanade assume that all pixels inside a small local window around a feature point undergo nearly the same motion. For a window with $N$ pixels indexed by $i$, each pixel contributes an equation
\begin{{equation}}
I_x(x_i,y_i)u + I_y(x_i,y_i)v = -I_t(x_i,y_i).
\end{{equation}}
Stacking all window equations produces the linear system
\begin{{equation}}
\underbrace{{\begin{{bmatrix}}
I_x(x_1,y_1) & I_y(x_1,y_1) \\
I_x(x_2,y_2) & I_y(x_2,y_2) \\
\vdots & \vdots \\
I_x(x_N,y_N) & I_y(x_N,y_N)
\end{{bmatrix}}}}_{{A}}
\underbrace{{\begin{{bmatrix}}u \\ v\end{{bmatrix}}}}_{{\bm{{d}}}}
=
\underbrace{{-\begin{{bmatrix}}
I_t(x_1,y_1) \\
I_t(x_2,y_2) \\
\vdots \\
I_t(x_N,y_N)
\end{{bmatrix}}}}_{{\bm{{b}}}}.
\end{{equation}}

The least-squares solution minimizes $\|A\bm{{d}} - \bm{{b}}\|_2^2$ and satisfies the normal equations
\begin{{equation}}
A^T A \bm{{d}} = A^T \bm{{b}}.
\end{{equation}}
When $A^T A$ is well-conditioned, the motion estimate is
\begin{{equation}}
\bm{{d}} = \begin{{bmatrix}}u \\ v\end{{bmatrix}} = (A^T A)^{{-1}} A^T \bm{{b}}.
\end{{equation}}
Strong corners are preferred because they generate gradients in both the $x$ and $y$ directions, which makes $A^T A$ invertible and stabilizes the least-squares estimate.

\section{{Part B.3: Bilinear interpolation derivation}}
Optical flow tracking often requires evaluating image intensity at sub-pixel locations. Suppose $(x,y)$ lies inside a unit grid cell bounded by the four pixels $(x_0,y_0)$, $(x_1,y_0)$, $(x_0,y_1)$, and $(x_1,y_1)$, where $x_1=x_0+1$ and $y_1=y_0+1$. Let
\begin{{equation}}
\alpha = x - x_0, \qquad \beta = y - y_0, \qquad 0 \le \alpha,\beta \le 1.
\end{{equation}}
Linear interpolation along the top row gives
\begin{{equation}}
I_{{top}}(x,y_0) = (1-\alpha)I(x_0,y_0) + \alpha I(x_1,y_0),
\end{{equation}}
and along the bottom row gives
\begin{{equation}}
I_{{bottom}}(x,y_1) = (1-\alpha)I(x_0,y_1) + \alpha I(x_1,y_1).
\end{{equation}}
Interpolating vertically between these two values yields the bilinear interpolation formula
\begin{{align}}
I(x,y) &= (1-\beta) I_{{top}}(x,y_0) + \beta I_{{bottom}}(x,y_1) \\
&= (1-\alpha)(1-\beta) I(x_0,y_0)
+ \alpha(1-\beta) I(x_1,y_0)
+ (1-\alpha)\beta I(x_0,y_1)
+ \alpha\beta I(x_1,y_1).
\end{{align}}
In the validation script, this formula is used to sample both intensities and spatial gradients whenever the predicted point in frame $t+1$ lands between integer pixel coordinates.

\section{{Part B.4: Validation procedure used in the scripts}}
For each required video, the validation pipeline performs the following steps.
\begin{{enumerate}}[leftmargin=1.5em]
    \item Extract frame $t$ and frame $t+1$ from a user-chosen index (default: {video1['used_frame_index']} for the currently generated report).
    \item Select 4-5 strong feature points in frame $t$. The script supports manual clicking for a literal interpretation of the assignment, and it also provides a Shi-Tomasi fallback for fully automatic execution.
    \item For each selected point, estimate the theoretical motion vector $(u,v)$ using a hand-coded iterative Lucas-Kanade update over a local window.
    \item Use bilinear interpolation while evaluating intensities and gradients at sub-pixel positions.
    \item Compute the predicted new position $(x+u, y+v)$.
    \item Estimate a reference location in frame $t+1$ via local template matching and compare it with the theoretical prediction.
    \item Save images with point overlays and a CSV table containing the numerical comparison.
\end{{enumerate}}

\section{{Part B.5: Validation results for Video 1 (slow\_traffic\_small.mp4)}}
Frames used: $t = {video1['used_frame_index']}$ and $t+1 = {video1['used_frame_index'] if isinstance(video1['used_frame_index'], str) else video1['used_frame_index'] + 1}$.

{video1_points_block}

{video1_overlay_block}

\begin{{table}}[H]
\centering
\caption{{Video 1 validation table: theoretical Lucas-Kanade prediction versus reference location in frame $t+1$.}}
\small
\begin{{tabular}}{{c c c c c c}}
\toprule
Point & Position in frame $t$ & Predicted position & Reference position & $(u,v)$ & Error (px) \\
\midrule
{v1_rows}
\\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Part B.6: Validation results for Video 2 (people\_walking\_traffic.mp4)}}
Frames used: $t = {video2['used_frame_index']}$ and $t+1 = {video2['used_frame_index'] if isinstance(video2['used_frame_index'], str) else video2['used_frame_index'] + 1}$.

{video2_points_block}

{video2_overlay_block}

\begin{{table}}[H]
\centering
\caption{{Video 2 validation table: theoretical Lucas-Kanade prediction versus reference location in frame $t+1$.}}
\small
\begin{{tabular}}{{c c c c c c}}
\toprule
Point & Position in frame $t$ & Predicted position & Reference position & $(u,v)$ & Error (px) \\
\midrule
{v2_rows}
\\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Discussion and interpretation}}
In the traffic video, one expects the strongest feature points to lie on high-contrast corners around vehicles, lane markings, or road-edge structure. Those features typically move with small but consistent displacements between consecutive frames. In the mixed pedestrian-and-traffic video, the motion field is often more heterogeneous because pedestrians, cars, and possibly background parallax can all contribute different flow directions and magnitudes. As a result, the pointwise validation errors are usually larger in the second video than in the first, especially near articulated human motion or partial occlusions.

The numerical table should be interpreted qualitatively rather than as a ground-truth benchmark. The theoretical prediction comes from a first-order brightness-constancy model over a small window, while the reference position comes from discrete template matching in the next frame. Small discrepancies are expected due to illumination changes, motion blur, occlusion, limited texture, and the fact that real video motion is not perfectly translational within every local window.

\section{{How this satisfies the assignment}}
\begin{{itemize}}[leftmargin=1.5em]
    \item The optical flow constraint equation is derived from brightness constancy.
    \item The Lucas-Kanade least-squares motion model for two consecutive frames is derived and explained.
    \item Bilinear interpolation is derived and used for sub-pixel intensity estimation.
    \item The scripts select 4-5 strong feature points, predict their new locations, compare against reference locations in frame $t+1$, and save visual overlays plus numerical tables.
    \item The same folder also contains dense optical flow videos produced with Farneback for both required videos.
\end{{itemize}}

\end{{document}}
"""
    return latex


def compile_latex_to_pdf(tex_path: Path, working_directory: Path) -> Path:
    """Compile a LaTeX document into PDF using pdflatex."""

    command = [
        "pdflatex",
        "-interaction=nonstopmode",
        "-halt-on-error",
        tex_path.name,
    ]
    result = subprocess.run(
        command,
        cwd=str(working_directory),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "pdflatex failed while building derivations.pdf\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )
    return working_directory / (tex_path.stem + ".pdf")


def build_pdf_with_placeholders(project_root: Path) -> Path:
    """Generate derivations.pdf using placeholders when validation images are absent."""

    return build_pdf_report(project_root=project_root, validation_results=[])


def build_pdf_report(project_root: Path, validation_results: List[Dict[str, object]]) -> Path:
    """Build derivations.pdf from LaTeX, optionally embedding generated figures."""

    ensure_directory(project_root)
    tex_source = build_derivations_latex(project_root=project_root, validation_results=validation_results)
    tex_path = project_root / "derivations.tex"
    pdf_path = project_root / "derivations.pdf"

    tex_path.write_text(tex_source, encoding="utf-8")
    built_pdf = compile_latex_to_pdf(tex_path=tex_path, working_directory=project_root)
    built_pdf.replace(pdf_path)

    # Clean auxiliary files produced by pdflatex so the project folder stays neat.
    for extension in (".aux", ".log", ".out"):
        aux_path = project_root / f"derivations{extension}"
        aux_path.unlink(missing_ok=True)
    tex_path.unlink(missing_ok=True)

    return pdf_path


def run_validation_for_assignment(
    project_root: Path,
    frame_index: int = 150,
    max_width: int = 960,
    manual_clicks: bool = False,
) -> List[Dict[str, object]]:
    """Run the validation pipeline for both required videos and rebuild the PDF."""

    project_root = project_root.resolve()
    sample_frames_dir = project_root / "sample_frames"
    ensure_directory(sample_frames_dir)

    results: List[Dict[str, object]] = []
    for label, filename in VIDEO_CONFIGS:
        video_path = project_root / filename
        if not video_path.exists():
            print(f"[WARNING] Skipping validation for missing video: {video_path.name}")
            continue

        print(f"[INFO] Running Part B validation for {video_path.name}")
        result = validate_video_pair(
            video_label=label,
            video_path=video_path,
            sample_frames_dir=sample_frames_dir,
            frame_index=frame_index,
            max_width=max_width,
            manual_clicks=manual_clicks,
        )
        results.append(result)

    pdf_path = build_pdf_report(project_root=project_root, validation_results=results)
    print(f"[INFO] Saved derivations PDF to: {pdf_path}")
    return results


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone execution."""

    parser = argparse.ArgumentParser(description="CSc 8830 Assignment 6 - motion tracking validation")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to the assignment root folder. Default: folder containing this script.",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=150,
        help="Frame index t used for extracting frame t and frame t+1. Default: 150.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="Maximum processing width used to resize large frames. Default: 960.",
    )
    parser.add_argument(
        "--manual-clicks",
        action="store_true",
        help="Allow manual clicking of 4-5 points instead of automatic Shi-Tomasi selection.",
    )
    return parser.parse_args()


def main() -> int:
    """Standalone entry point."""

    args = parse_args()
    run_validation_for_assignment(
        project_root=args.project_root,
        frame_index=args.frame_index,
        max_width=args.max_width,
        manual_clicks=args.manual_clicks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
