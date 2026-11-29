"""Slide and background image loader.

Converts .pptx, .pdf, or image inputs into a normalized PNG background image
for annotation planning and video rendering.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation


TARGET_WIDTH = 1280
TARGET_HEIGHT = 720


def load_background_image(input_path: str, output_png: str) -> Tuple[str, int, int]:
    """Convert an input slide (.pptx, .pdf, or image) to a PNG at output_png.

    Returns (output_png, width, height).
    """
    src = Path(input_path)
    ext = src.suffix.lower()
    out = Path(output_png)
    out.parent.mkdir(parents=True, exist_ok=True)

    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        img = Image.open(src).convert("RGB")
        img = _fit_to_canvas(img, TARGET_WIDTH, TARGET_HEIGHT)
        img.save(out, "PNG")
        return str(out), img.width, img.height

    if ext == ".pdf":
        doc = fitz.open(str(src))
        page = doc[0]
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        img = _fit_to_canvas(img, TARGET_WIDTH, TARGET_HEIGHT)
        img.save(out, "PNG")
        return str(out), img.width, img.height

    if ext in {".pptx", ".ppt"}:
        # 1. Try LibreOffice headless if installed
        soffice = shutil.which("soffice") or shutil.which("libreoffice")
        if soffice:
            try:
                tmp_dir = out.parent / "_pptx_tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(tmp_dir), str(src)],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                pdf_path = tmp_dir / f"{src.stem}.pdf"
                if pdf_path.exists():
                    doc = fitz.open(str(pdf_path))
                    pix = doc[0].get_pixmap(dpi=200)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    img = _fit_to_canvas(img, TARGET_WIDTH, TARGET_HEIGHT)
                    img.save(out, "PNG")
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    return str(out), img.width, img.height
            except Exception:
                pass

        # 2. Try Microsoft PowerPoint COM automation on Windows
        if os.name == "nt":
            try:
                ps_cmd = (
                    f"$ppt = New-Object -ComObject PowerPoint.Application; "
                    f"$pres = $ppt.Presentations.Open('{str(src.resolve())}', $true, $false, $false); "
                    f"$pres.Slides.Item(1).Export('{str(out.resolve())}', 'PNG', {TARGET_WIDTH}, {TARGET_HEIGHT}); "
                    f"$pres.Close(); $ppt.Quit()"
                )
                res = subprocess.run(
                    ["powershell", "-NoProfile", "-Command", ps_cmd],
                    capture_output=True,
                    text=True,
                    timeout=45,
                )
                if res.returncode == 0 and out.exists():
                    img = Image.open(out).convert("RGB")
                    img = _fit_to_canvas(img, TARGET_WIDTH, TARGET_HEIGHT)
                    img.save(out, "PNG")
                    return str(out), img.width, img.height
            except Exception:
                pass

        # 3. Pure-Python fallback using python-pptx + Pillow
        img = _render_pptx_fallback(src)
        img.save(out, "PNG")
        return str(out), img.width, img.height

    raise ValueError(f"Unsupported background file format: {ext}")


def _fit_to_canvas(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Resize image preserving aspect ratio onto a clean canvas (even dimensions for video)."""
    src_w, src_h = img.size
    if src_w == target_w and src_h == target_h:
        return img
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(2, int(round(src_w * scale)) // 2 * 2)
    new_h = max(2, int(round(src_h * scale)) // 2 * 2)
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (255, 255, 255))
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def _get_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf" if bold else "C:/Windows/Fonts/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, max(10, size_px))
            except Exception:
                continue
    return ImageFont.load_default()


def _render_pptx_fallback(pptx_path: Path) -> Image.Image:
    """Render slide 1 of a PPTX file using python-pptx + Pillow when PowerPoint/LibreOffice is unavailable."""
    prs = Presentation(str(pptx_path))
    slide_w = prs.slide_width or 12192000  # 13.333 in in EMUs
    slide_h = prs.slide_height or 6858000  # 7.5 in in EMUs

    canvas_w = TARGET_WIDTH
    canvas_h = int(round(TARGET_WIDTH * (slide_h / slide_w)))
    if canvas_h % 2 != 0:
        canvas_h += 1

    scale_x = canvas_w / slide_w
    scale_y = canvas_h / slide_h

    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    if not prs.slides:
        return img

    slide = prs.slides[0]
    from io import BytesIO

    # Render shapes in order
    for shape in slide.shapes:
        left = int((shape.left or 0) * scale_x)
        top = int((shape.top or 0) * scale_y)
        width = int((shape.width or 0) * scale_x)
        height = int((shape.height or 0) * scale_y)

        # Embedded picture
        if shape.shape_type == 13:  # PICTURE
            try:
                pic = Image.open(BytesIO(shape.image.blob)).convert("RGBA")
                pic = pic.resize((max(1, width), max(1, height)), Image.Resampling.LANCZOS)
                img.paste(pic, (left, top), pic)
            except Exception:
                pass
            continue

        # Text frame
        if shape.has_text_frame:
            cur_y = top + 4
            for para in shape.text_frame.paragraphs:
                text = para.text.strip()
                if not text:
                    cur_y += 14
                    continue
                # Determine font size from first run or default 20pt
                pt = 20.0
                bold = False
                color = (20, 20, 20)
                for run in para.runs:
                    if run.font.size is not None:
                        pt = run.font.size.pt
                    if run.font.bold:
                        bold = True
                    try:
                        if run.font.color and run.font.color.rgb:
                            rgb = run.font.color.rgb
                            color = (rgb[0], rgb[1], rgb[2])
                    except Exception:
                        pass
                    break

                px_size = max(14, int(pt * (canvas_w / 960.0)))
                font = _get_font(px_size, bold=bold)
                # Word wrap within shape width
                max_w = max(100, width - 8)
                lines = _wrap_text(draw, text, font, max_w)
                for line in lines:
                    draw.text((left + 4, cur_y), line, fill=color, font=font)
                    bbox = draw.textbbox((0, 0), line, font=font)
                    cur_y += (bbox[3] - bbox[1]) + 8
                cur_y += 6

    return _fit_to_canvas(img, TARGET_WIDTH, TARGET_HEIGHT)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if bbox[2] - bbox[0] <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines
