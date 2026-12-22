"""PDF -> chunks without cloud services (PyMuPDF + Tesseract).

Used for offline development and CI, and as a fallback. Native pages use the
PDF text layer and PyMuPDF table detection; image-only pages are rendered and
OCR'd with Tesseract after table ruling lines are erased (grid lines otherwise
come back as `|`, `[` and `I` characters and merge cells). Handwriting is not
supported here; use Document Intelligence for that.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract
from PIL import Image

from ingestion.extract_docintel import MAX_WORDS, _slug

HEADING_RE = re.compile(r"^\d+(\.\d+)*\s+[A-Z]")


def _clean_for_ocr(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    h = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1)))
    v = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 60)))
    gray[cv2.dilate(h | v, np.ones((3, 3), np.uint8)) > 0] = 255
    return cv2.medianBlur(gray, 3)


def _ocr(page: pymupdf.Page, dpi: int = 300) -> tuple[list[str], float]:
    pix = page.get_pixmap(dpi=dpi)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    data = pytesseract.image_to_data(
        Image.fromarray(_clean_for_ocr(rgb)), output_type=pytesseract.Output.DICT, config="--psm 4"
    )
    lines: dict[tuple, list[str]] = {}
    confs = []
    for i, word in enumerate(data["text"]):
        if word.strip() and float(data["conf"][i]) >= 0:
            lines.setdefault((data["block_num"][i], data["par_num"][i], data["line_num"][i]), []).append(word)
            confs.append(float(data["conf"][i]))
    return [" ".join(ws) for ws in lines.values()], round(statistics.mean(confs), 1) if confs else 0.0


NUMERIC_LINE_RE = re.compile(r"^[\d.\s%-]+$")


def _page_items(page: pymupdf.Page) -> list[tuple[float, str, object]]:
    """Text blocks and table rows of a native page, in reading order."""
    items: list[tuple[float, str, object]] = []
    boxes = []
    for t in page.find_tables().tables:
        rows = [[" ".join((c or "").split()) for c in r] for r in t.extract()]
        rows = [r for r in rows if any(r)]
        if len(rows) >= 2:
            boxes.append(t.bbox)
            items.append((t.bbox[1], "table", rows))
    for b in page.get_text("blocks"):
        if any(tb[0] - 2 <= b[0] <= tb[2] + 2 and tb[1] - 2 <= b[1] <= tb[3] + 2 for tb in boxes):
            continue
        items.append((b[1], "text", " ".join(b[4].split())))
    return sorted(items, key=lambda x: x[0])


def _flush(raw: list[dict], buf: list[str], meta: dict, section: str | None) -> None:
    words = " ".join(buf).split()
    for i in range(0, len(words), MAX_WORDS):
        raw.append({**meta, "content": " ".join(words[i : i + MAX_WORDS]), "section_title": section})
    buf.clear()


def extract_pdf(path: Path) -> list[dict]:
    slug, name = _slug(path.name), path.name
    raw: list[dict] = []
    section: str | None = None
    doc = pymupdf.open(path)
    for page in doc:
        pno = page.number + 1
        scanned = len(page.get_text().strip()) < 25 and bool(page.get_images())
        meta = {"page": pno, "extraction": "tesseract" if scanned else "native", "ocr_confidence": None}
        if scanned:
            lines, meta["ocr_confidence"] = _ocr(page)
            items = [(0.0, "text", ln) for ln in lines]
        else:
            items = _page_items(page)
        buf: list[str] = []
        header: str | None = None

        for _, kind, value in items:
            prefix = f"{section}. " if section else ""
            if kind == "table":
                _flush(raw, buf, meta, section)
                head, *rows = value
                for r in rows:
                    pairs = "; ".join(f"{h}: {v}" for h, v in zip(head, r, strict=False) if v)
                    raw.append({**meta, "content": prefix + pairs, "section_title": section})
                continue
            if HEADING_RE.match(value) and len(value) < 80:
                _flush(raw, buf, meta, section)
                section, header = value, None
                continue
            if scanned and NUMERIC_LINE_RE.match(value) and header:
                # OCR'd table row: keep it as its own chunk next to its header line
                _flush(raw, buf, meta, section)
                raw.append({**meta, "content": f"{prefix}{header}: {value}", "section_title": section})
                continue
            if scanned and not buf and not any(ch.isdigit() for ch in value) and len(value.split()) <= 6:
                header = value  # a short label line just under a heading is likely a table header
            buf.append(value)
        _flush(raw, buf, meta, section)
    doc.close()

    out, counters = [], {}
    for c in raw:
        counters[c["page"]] = counters.get(c["page"], 0) + 1
        cid = f"{slug}_p{c['page']}_c{counters[c['page']]}"
        out.append(
            {
                "id": cid,
                "manual_name": name,
                "page": c["page"],
                "chunk_id": cid,
                "content": c["content"],
                "section_title": c["section_title"],
                "image_caption": None,
                "extraction": c["extraction"],
                "ocr_confidence": c["ocr_confidence"],
                "handwritten": False,
            }
        )
    return out
