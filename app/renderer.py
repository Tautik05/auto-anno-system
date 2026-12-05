"""Progressive natural-stroke annotation renderer and FFmpeg video muxer."""

from __future__ import annotations

import math
import os
import subprocess
from typing import Any, Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.handwriting import Stroke, build_write_strokes


FPS = 24


def _hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    c = (hex_color or "#111827").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        return (39, 24, 17)
    return (int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16))


def _densify_polyline(
    corners: List[Tuple[float, float]],
    steps_per_seg: int,
    jitter: float,
    rng: np.random.Generator,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for i in range(len(corners) - 1):
        x1, y1 = corners[i]
        x2, y2 = corners[i + 1]
        for s in range(steps_per_seg):
            t = s / steps_per_seg
            jx = float(rng.normal(0, jitter)) if 0 < s < steps_per_seg else 0.0
            jy = float(rng.normal(0, jitter)) if 0 < s < steps_per_seg else 0.0
            pts.append((x1 + (x2 - x1) * t + jx, y1 + (y2 - y1) * t + jy))
    pts.append(corners[-1])
    return pts


def _polyline_points_for_action(
    action: Dict[str, Any], w: int, h: int, seed: int
) -> List[Tuple[float, float]]:
    """Convert a geometric annotation action into a dense list of (x, y) pixel points."""
    rng = np.random.default_rng(seed)
    atype = action["type"]

    def px(nx: float) -> float:
        return nx * w / 1000.0

    def py(ny: float) -> float:
        return ny * h / 1000.0

    if atype == "underline":
        x1, y1 = px(action["x1"]), py(action["y1"])
        x2, y2 = px(action["x2"]), py(action["y2"])
        n = 36
        pts = []
        for i in range(n + 1):
            t = i / n
            x = x1 + (x2 - x1) * t
            y = y1 + (y2 - y1) * t + math.sin(t * math.pi * 2.5) * 1.5
            pts.append((x, y))
        return pts

    if atype == "circle":
        cx, cy = px(action["cx"]), py(action["cy"])
        rx, ry = max(8.0, px(action.get("rx", 40))), max(8.0, py(action.get("ry", 25)))
        n = 48
        pts = []
        for i in range(n + 1):
            ang = -math.pi / 2 + (2 * math.pi * i / n)
            wobble = 1.0 + 0.03 * math.sin(ang * 3 + seed)
            pts.append((cx + rx * wobble * math.cos(ang), cy + ry * wobble * math.sin(ang)))
        return pts

    if atype == "box":
        x1, y1 = px(action["x1"]), py(action["y1"])
        x2, y2 = px(action["x2"]), py(action["y2"])
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
        return _densify_polyline(corners, steps_per_seg=14, jitter=0.8, rng=rng)

    if atype == "tick":
        x, y = px(action["x"]), py(action["y"])
        s = action.get("size", 24) * (h / 720.0)
        corners = [(x - s * 0.45, y + s * 0.05), (x - s * 0.05, y + s * 0.45), (x + s * 0.65, y - s * 0.45)]
        return _densify_polyline(corners, steps_per_seg=12, jitter=0.4, rng=rng)

    if atype in {"arrow", "freehand"}:
        raw = [(px(pt[0]), py(pt[1])) for pt in action.get("points", [])]
        if len(raw) < 2:
            return raw
        return _densify_polyline(raw, steps_per_seg=16, jitter=0.6, rng=rng)

    return []


def _draw_partial_polyline(
    img_bgr: np.ndarray,
    pts: List[Tuple[float, float]],
    progress: float,
    bgr: Tuple[int, int, int],
    thickness: int,
    with_arrow_head: bool = False,
) -> None:
    if len(pts) < 2 or progress <= 0:
        return
    max_idx = max(1, min(len(pts) - 1, int(round(progress * (len(pts) - 1)))))
    sub = np.array(pts[: max_idx + 1], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img_bgr, [sub], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)

    if with_arrow_head and progress >= 0.92 and len(pts) >= 2:
        p1 = pts[-2]
        p2 = pts[-1]
        ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
        head_len = max(10, thickness * 4)
        for sign in (-1, 1):
            hx = int(round(p2[0] - head_len * math.cos(ang + sign * 0.48)))
            hy = int(round(p2[1] - head_len * math.sin(ang + sign * 0.48)))
            cv2.line(
                img_bgr,
                (int(round(p2[0])), int(round(p2[1]))),
                (hx, hy),
                bgr,
                thickness,
                cv2.LINE_AA,
            )


def _draw_write_strokes(
    img_bgr: np.ndarray,
    strokes: List[Stroke],
    stroke_cum_lens: List[float],
    total_len: float,
    progress: float,
    bgr: Tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw handwritten vector strokes progressively by arc length."""
    if not strokes or progress <= 0 or total_len <= 0:
        return

    target_len = total_len * min(1.0, max(0.0, progress))

    for idx, st in enumerate(strokes):
        if len(st) < 2:
            continue
        prev_cum = stroke_cum_lens[idx]
        next_cum = stroke_cum_lens[idx + 1]
        if target_len <= prev_cum:
            break

        if target_len >= next_cum:
            sub = np.array(st, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img_bgr, [sub], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)
        else:
            frac = (target_len - prev_cum) / max(1e-6, next_cum - prev_cum)
            max_pt = max(1, min(len(st) - 1, int(round(frac * (len(st) - 1)))))
            sub = np.array(st[: max_pt + 1], dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(img_bgr, [sub], isClosed=False, color=bgr, thickness=thickness, lineType=cv2.LINE_AA)
            break


def _compute_stroke_lengths(strokes: List[Stroke]) -> Tuple[List[float], float]:
    cum = [0.0]
    total = 0.0
    for st in strokes:
        seg_len = 0.0
        for i in range(len(st) - 1):
            dx = st[i + 1][0] - st[i][0]
            dy = st[i + 1][1] - st[i][1]
            seg_len += math.hypot(dx, dy)
        total += max(1.0, seg_len)
        cum.append(total)
    return cum, total


def render_annotated_video(
    background_png: str,
    audio_path: str,
    plan: Dict[str, Any],
    duration: float,
    output_mp4: str,
    fps: int = FPS,
) -> str:
    """Render all annotations progressively over background_png and mux audio_path into output_mp4."""
    bg_bgr = cv2.imread(background_png, cv2.IMREAD_COLOR)
    if bg_bgr is None:
        raise RuntimeError(f"Could not read background image: {background_png}")
    h, w = bg_bgr.shape[:2]

    annotations = plan.get("annotations", [])

    prepared: List[Dict[str, Any]] = []
    for idx, act in enumerate(annotations):
        atype = act["type"]
        item = dict(act)
        item["_bgr"] = _hex_to_bgr(act.get("color", "#111827"))
        item["_thickness"] = max(2, int(round(act.get("stroke_width", 3) * (h / 720.0))))

        if atype == "write":
            x_px = act.get("x", 480) * w / 1000.0
            y_px = act.get("y", 120) * h / 1000.0
            size_px = max(20.0, float(act.get("font_size", 28)) * (h / 720.0) * 1.12)
            strokes, bbox = build_write_strokes(act.get("text", ""), x_px, y_px, size_px, seed=idx + 101)

            # Auto-fit if line extends past right margin
            max_allowed_x = w - 24.0
            if bbox[2] > max_allowed_x and bbox[2] > x_px:
                avail = max(120.0, max_allowed_x - x_px)
                scale = avail / (bbox[2] - x_px)
                strokes, bbox = build_write_strokes(
                    act.get("text", ""), x_px, y_px, max(16.0, size_px * scale), seed=idx + 101
                )

            cum_lens, total_len = _compute_stroke_lengths(strokes)
            item["_strokes"] = strokes
            item["_cum_lens"] = cum_lens
            item["_total_len"] = total_len
            item["_thickness"] = max(2, int(round(2.4 * (h / 720.0))))
            prepared.append(item)

            # If this write step should be boxed, compute the box from its exact rendered bbox!
            if act.get("boxed"):
                pad_x = 14.0
                pad_y = 10.0
                bx1 = max(4.0, bbox[0] - pad_x)
                by1 = max(4.0, bbox[1] - pad_y)
                bx2 = min(w - 4.0, bbox[2] + pad_x)
                by2 = min(h - 4.0, bbox[3] + pad_y)
                rng = np.random.default_rng(idx + 999)
                box_pts = _densify_polyline(
                    [(bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2), (bx1, by1)],
                    steps_per_seg=14,
                    jitter=0.8,
                    rng=rng,
                )
                b_start = float(act.get("box_start_time", act["end_time"]))
                b_end = float(act.get("box_end_time", min(duration, b_start + 0.6)))
                if b_end <= b_start:
                    b_end = min(duration, b_start + 0.4)
                prepared.append(
                    {
                        "type": "box",
                        "start_time": b_start,
                        "end_time": b_end,
                        "_pts": box_pts,
                        "_bgr": _hex_to_bgr(act.get("box_color", "#16A34A")),
                        "_thickness": max(2, int(round(3.0 * (h / 720.0)))),
                    }
                )
        elif atype == "highlight":
            item["_rect"] = (
                int(round(act["x1"] * w / 1000.0)),
                int(round(act["y1"] * h / 1000.0)),
                int(round(act["x2"] * w / 1000.0)),
                int(round(act["y2"] * h / 1000.0)),
            )
            prepared.append(item)
        else:
            item["_pts"] = _polyline_points_for_action(act, w, h, seed=idx + 17)
            prepared.append(item)

    total_frames = max(1, int(math.ceil(duration * fps)))
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    os.makedirs(os.path.dirname(os.path.abspath(output_mp4)), exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(audio_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "stillimage",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        str(output_mp4),
    ]

    for item in prepared:
        item["_settled"] = False

    def _apply_item(canvas: np.ndarray, item: Dict[str, Any], prog: float) -> None:
        atype = item["type"]
        if atype == "highlight":
            x1, y1, x2, y2 = item["_rect"]
            cur_x2 = int(round(x1 + (x2 - x1) * prog))
            if cur_x2 > x1 and y2 > y1:
                overlay = canvas.copy()
                cv2.rectangle(overlay, (x1, y1), (cur_x2, y2), item["_bgr"], -1)
                cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)
        elif atype == "write":
            _draw_write_strokes(
                canvas,
                item["_strokes"],
                item["_cum_lens"],
                item["_total_len"],
                prog,
                item["_bgr"],
                item["_thickness"],
            )
        else:
            _draw_partial_polyline(
                canvas,
                item["_pts"],
                prog,
                item["_bgr"],
                item["_thickness"],
                with_arrow_head=(atype == "arrow"),
            )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    settled_canvas = bg_bgr.copy()
    last_frame_bytes: bytes | None = None

    try:
        for f_idx in range(total_frames):
            t = f_idx / float(fps)
            canvas_dirty = False

            # 1. Bake any newly completed annotations onto settled_canvas once
            for item in prepared:
                if not item["_settled"] and t >= item["end_time"]:
                    _apply_item(settled_canvas, item, 1.0)
                    item["_settled"] = True
                    canvas_dirty = True

            # 2. Gather only currently animating items
            active_items = [
                item for item in prepared
                if not item["_settled"] and item["start_time"] <= t < item["end_time"]
            ]

            # 3. Fast path: during pauses with no active strokes, reuse exact previous frame bytes
            if not active_items and not canvas_dirty and last_frame_bytes is not None:
                proc.stdin.write(last_frame_bytes)
                continue

            if not active_items:
                last_frame_bytes = settled_canvas.tobytes()
                proc.stdin.write(last_frame_bytes)
                continue

            frame = settled_canvas.copy()
            for item in active_items:
                raw_p = min(1.0, max(0.0, (t - item["start_time"]) / max(0.05, item["end_time"] - item["start_time"])))
                # Blend smoothstep with linear for natural human stylus acceleration/deceleration
                smooth_p = raw_p * raw_p * (3.0 - 2.0 * raw_p)
                prog = 0.45 * smooth_p + 0.55 * raw_p
                _apply_item(frame, item, prog)

            last_frame_bytes = frame.tobytes()
            proc.stdin.write(last_frame_bytes)
    finally:
        proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg encoding failed (exit {ret}): {stderr_bytes.decode(errors='ignore')}")

    return output_mp4
