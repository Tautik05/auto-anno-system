"""Stage 4: Deterministic Pydantic validation and safe Python correction for annotation plans."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError


SUPPORTED_OPS = {"write", "underline", "highlight", "circle", "box", "arrow", "tick", "freehand"}

COLOR_ALIASES = {
    "red": "#DC2626",
    "blue": "#1D4ED8",
    "green": "#16A34A",
    "yellow": "#FACC15",
    "black": "#111827",
    "orange": "#EA580C",
    "purple": "#7C3AED",
}


class PlanValidationError(ValueError):
    """Raised when an annotation plan has unrecoverable validation errors."""


class RawAction(BaseModel):
    op: Optional[str] = None
    type: Optional[str] = None
    t: Optional[float] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    duration: Optional[float] = None
    x: Optional[int] = None
    y: Optional[int] = None
    x1: Optional[int] = None
    y1: Optional[int] = None
    x2: Optional[int] = None
    y2: Optional[int] = None
    cx: Optional[int] = None
    cy: Optional[int] = None
    rx: Optional[int] = None
    ry: Optional[int] = None
    points: Optional[List[List[int]]] = None
    text: Optional[str] = None
    target: Optional[str] = None
    color: Optional[str] = "#111827"
    stroke_width: Optional[int] = 3
    font_size: Optional[int] = 28
    size: Optional[int] = 24
    boxed: Optional[bool] = False
    box_color: Optional[str] = "#16A34A"
    box_start_time: Optional[float] = None
    box_end_time: Optional[float] = None


def _normalize_color(c: Optional[str], default: str = "#111827") -> str:
    if not c:
        return default
    s = c.strip().lower()
    if s in COLOR_ALIASES:
        return COLOR_ALIASES[s]
    if s.startswith("#") and len(s) in (4, 7):
        return c.strip()
    return default


def _clamp(v: float, lo: int = 0, hi: int = 1000) -> int:
    return int(max(lo, min(hi, round(v))))


def _balanced_braces(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _fix_math_expr(text: str) -> str:
    t = text.strip()
    if not t:
        return t
    # Auto-close missing trailing braces if safely recoverable
    open_cnt = t.count("{")
    close_cnt = t.count("}")
    if open_cnt > close_cnt:
        t += "}" * (open_cnt - close_cnt)
    return t


def _find_target_bbox(target: str, slide_analysis: Dict[str, Any]) -> Optional[List[int]]:
    if not target or not slide_analysis:
        return None
    q = target.strip().lower()
    for reg in slide_analysis.get("regions", []):
        rid = str(reg.get("id", "")).lower()
        rtxt = str(reg.get("text", "")).lower()
        bbox = reg.get("bbox")
        if bbox and len(bbox) == 4 and (q == rid or q in rtxt):
            return [int(v) for v in bbox]
    return None


def _align_to_words(
    approx_start: float,
    text_hint: str,
    word_segments: Optional[List[Any]],
    min_score: int = 1,
    max_backward_s: float = 4.0,
    max_forward_s: float = 4.0,
) -> Optional[Tuple[float, float]]:
    """Snap an action's start/end time to matching spoken words in local Whisper word_segments."""
    if not word_segments or not text_hint:
        return None
    import re

    tokens = [t for t in re.findall(r"[a-z0-9]+", text_hint.lower()) if len(t) >= 1]
    if not tokens:
        return None

    # Flatten words within the allowed asymmetric window around approx_start
    nearby = []
    for seg in word_segments:
        for w in getattr(seg, "words", []) or []:
            if (approx_start - max_backward_s) <= w.start <= (approx_start + max_forward_s):
                clean = re.sub(r"[^a-z0-9]", "", w.word.lower())
                if clean:
                    nearby.append((clean, float(w.start), float(w.end)))
    if not nearby:
        return None

    # Find best matching word or short phrase
    best_score = 0
    best_span: Optional[Tuple[float, float]] = None
    for i, (cw, ws, we) in enumerate(nearby):
        if cw in tokens or any(tok in cw for tok in tokens if len(tok) >= 2):
            matched = {cw}
            span_end = we
            for j in range(i + 1, min(len(nearby), i + 5)):
                nw, _, nwe = nearby[j]
                if nw in tokens and nw not in matched:
                    matched.add(nw)
                    span_end = nwe
            score = len(matched)
            if score >= min_score and score > best_score:
                best_score = score
                best_span = (ws, max(ws + 0.6, span_end))
    return best_span


def validate_and_normalize_plan(
    raw_plan: Dict[str, Any],
    duration: float,
    slide_analysis: Optional[Dict[str, Any]] = None,
    word_segments: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Validate raw Gemini plan with Pydantic and deterministically normalize/repair safe issues.

    Raises PlanValidationError on unrecoverable errors.
    """
    if not isinstance(raw_plan, dict):
        raise PlanValidationError("Annotation plan must be a JSON object.")

    raw_items = raw_plan.get("actions")
    if raw_items is None:
        raw_items = raw_plan.get("annotations")
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        raise PlanValidationError("Annotation plan contains no actions.")

    normalized: List[Dict[str, Any]] = []
    errors: List[str] = []

    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            errors.append(f"Action {idx} is not an object.")
            continue
        try:
            act = RawAction.model_validate(raw)
        except ValidationError as exc:
            errors.append(f"Action {idx} schema error: {exc}")
            continue

        op = (act.op or act.type or "").strip().lower()
        if op not in SUPPORTED_OPS:
            errors.append(f"Action {idx} has unsupported operation '{op}'.")
            continue

        start = act.start_time if act.start_time is not None else (act.t if act.t is not None else 0.0)
        start = max(0.0, float(start))
        if start >= duration:
            # Safely skip actions that start after audio ends
            continue

        # Snap to local word-level timestamps when a target/text hint matches nearby speech
        hint = act.target or act.text or ""
        if op == "write":
            aligned = _align_to_words(start, hint, word_segments, min_score=2, max_backward_s=0.3, max_forward_s=4.5)
        elif op in {"underline", "highlight", "circle", "tick"}:
            aligned = _align_to_words(start, hint, word_segments, min_score=1, max_backward_s=2.0, max_forward_s=4.5)
        else:
            aligned = None
        if aligned is not None:
            # Slight natural human reaction offset (+0.15s) so narration leads the pen slightly
            start = max(0.0, min(duration - 0.4, aligned[0] + 0.15))

        # Compute realistic human-paced minimum duration without lagging past fast speech
        if op == "write":
            txt_len = len((act.text or "").strip())
            min_human_dur = max(1.8, min(4.8, txt_len * 0.13))
        elif op in {"underline", "highlight"}:
            min_human_dur = 0.9
        elif op in {"circle", "box", "arrow", "freehand"}:
            min_human_dur = 0.9
        elif op == "tick":
            min_human_dur = 0.6
        else:
            min_human_dur = 0.85

        if act.end_time is not None:
            end = max(float(act.end_time), start + min_human_dur)
        elif act.duration is not None:
            end = start + max(min_human_dur, float(act.duration))
        elif aligned is not None:
            end = max(aligned[1], start + min_human_dur)
        else:
            end = start + min_human_dur

        end = min(duration, end)
        if end <= start:
            end = min(duration, start + 0.35)
        if end <= start:
            continue

        item: Dict[str, Any] = {
            "type": op,
            "start_time": round(start, 3),
            "end_time": round(end, 3),
            "color": _normalize_color(act.color),
            "stroke_width": max(1, min(10, int(act.stroke_width or 3))),
        }

        target_bbox = _find_target_bbox(act.target or "", slide_analysis or {})

        if op == "write":
            txt = _fix_math_expr(act.text or "")
            if not txt or not _balanced_braces(txt):
                errors.append(f"Write action {idx} has empty or invalid expression: '{act.text}'")
                continue
            item["text"] = txt
            item["x"] = _clamp(act.x if act.x is not None else 440, 20, 920)
            item["y"] = _clamp(act.y if act.y is not None else 150, 30, 940)
            item["font_size"] = max(16, min(48, int(act.font_size or 28)))
            if act.boxed:
                item["boxed"] = True
                item["box_color"] = _normalize_color(act.box_color, "#16A34A")
                b_start = act.box_start_time if act.box_start_time is not None else end
                b_end = act.box_end_time if act.box_end_time is not None else min(duration, b_start + 0.6)
                item["box_start_time"] = round(max(start, min(duration, float(b_start))), 3)
                item["box_end_time"] = round(max(item["box_start_time"] + 0.2, min(duration, float(b_end))), 3)

        elif op in {"underline", "highlight", "box"}:
            if op == "box" and (act.target or "").strip().lower() == "question":
                errors.append(f"Skipped box around full question at action {idx}.")
                continue
            if None not in (act.x1, act.y1, act.x2, act.y2):
                x1, y1, x2, y2 = act.x1, act.y1, act.x2, act.y2
            elif target_bbox is not None:
                x1, y1, x2, y2 = target_bbox
                if op == "underline":
                    y1 = y2
            else:
                errors.append(f"{op} action {idx} missing coordinates and no matching target region.")
                continue
            if op == "box" and abs(x2 - x1) > 550 and max(y1, y2) < 250:
                errors.append(f"Skipped overly wide box on question header at action {idx}.")
                continue
            item["x1"] = _clamp(x1)
            item["y1"] = _clamp(y1)
            item["x2"] = _clamp(x2)
            item["y2"] = _clamp(y2)
            if op == "highlight" and item["color"] == "#111827":
                item["color"] = "#FACC15"

        elif op == "circle":
            if None not in (act.cx, act.cy):
                item["cx"] = _clamp(act.cx)
                item["cy"] = _clamp(act.cy)
                item["rx"] = _clamp(act.rx or 45, 8, 400)
                item["ry"] = _clamp(act.ry or 28, 8, 400)
            elif target_bbox is not None:
                bx1, by1, bx2, by2 = target_bbox
                item["cx"] = _clamp((bx1 + bx2) / 2)
                item["cy"] = _clamp((by1 + by2) / 2)
                item["rx"] = _clamp(max(12, (bx2 - bx1) / 2 + 10), 8, 400)
                item["ry"] = _clamp(max(12, (by2 - by1) / 2 + 8), 8, 400)
            else:
                errors.append(f"circle action {idx} missing cx/cy and no matching target.")
                continue

        elif op == "tick":
            if None not in (act.x, act.y):
                item["x"] = _clamp(act.x)
                item["y"] = _clamp(act.y)
            elif target_bbox is not None:
                item["x"] = _clamp(target_bbox[2] + 18)
                item["y"] = _clamp((target_bbox[1] + target_bbox[3]) / 2)
            else:
                errors.append(f"tick action {idx} missing x/y and no matching target.")
                continue
            item["size"] = max(12, min(64, int(act.size or 24)))
            if item["color"] == "#111827":
                item["color"] = "#16A34A"

        elif op in {"arrow", "freehand"}:
            pts = act.points or []
            if len(pts) < 2:
                errors.append(f"{op} action {idx} requires at least 2 points.")
                continue
            item["points"] = [[_clamp(p[0]), _clamp(p[1])] for p in pts if len(p) >= 2]
            if len(item["points"]) < 2:
                errors.append(f"{op} action {idx} has invalid points.")
                continue

        normalized.append(item)

    if not normalized:
        raise PlanValidationError("No valid annotations remained after validation: " + "; ".join(errors[:5]))

    # Chronological sort
    normalized.sort(key=lambda a: (a["start_time"], a["end_time"]))

    # Prevent vertical overlap between consecutive `write` lines in the same column
    # and pace each write step to fill its speaking window naturally without rushing
    write_items = [item for item in normalized if item["type"] == "write"]
    for idx_w, item in enumerate(write_items):
        if idx_w + 1 < len(write_items):
            next_start = write_items[idx_w + 1]["start_time"]
            max_end = max(item["start_time"] + 1.2, next_start - 0.25)
            # If the teacher has a long speaking window before the next step, pace writing smoothly
            target_end = min(max_end, item["start_time"] + max(2.2, len(item["text"]) * 0.16))
            if target_end > item["end_time"]:
                item["end_time"] = round(min(duration, target_end), 3)
        if item.get("boxed"):
            b_start = max(item["end_time"], item.get("box_start_time", item["end_time"]))
            b_end = max(b_start + 0.55, item.get("box_end_time", b_start + 0.7))
            item["box_start_time"] = round(min(duration - 0.2, b_start), 3)
            item["box_end_time"] = round(min(duration, b_end), 3)

    prev_writes: List[Dict[str, Any]] = []
    for item in normalized:
        if item["type"] != "write":
            continue
        for pw in prev_writes:
            if abs(item["x"] - pw["x"]) < 240 and abs(item["y"] - pw["y"]) < 72:
                item["y"] = min(940, pw["y"] + 78)
        prev_writes.append(item)

    return {
        "annotations": normalized,
        "validation_warnings": errors,
    }
