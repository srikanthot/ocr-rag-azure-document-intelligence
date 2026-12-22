"""PDF -> chunks with Azure AI Document Intelligence (prebuilt-layout).

The layout model returns OCR text for scanned and handwritten pages, reading
order, paragraph roles (title, section heading, page header/footer), tables
with cell positions, and figures with captions. This module turns that result
into chunks in the index schema:

* page headers, footers and page numbers are dropped
* paragraphs are grouped under their section heading
* tables become one Markdown chunk plus one chunk per row with the header
  repeated, so "value for X" questions retrieve the right row
* figures become chunks from their caption and the text inside them; with
  CAPTION_FIGURES=1 a vision model describes the cropped figure
  (stored in `image_caption`)
* text Document Intelligence marks as handwritten is flagged on the chunk
* each chunk records the page's mean OCR word confidence

`chunks_from_layout()` works on the plain dict (`result.as_dict()`), so it is
unit-tested with a recorded response and needs no Azure call.
"""

from __future__ import annotations

import logging
import re
import statistics
from pathlib import Path

logger = logging.getLogger(__name__)

SKIP_ROLES = {"pageHeader", "pageFooter", "pageNumber"}
HEADING_ROLES = {"title", "sectionHeading"}
MAX_WORDS = 220


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", Path(name).stem.lower()).strip("_")


def _page_of(obj: dict) -> int:
    regions = obj.get("boundingRegions") or [{}]
    return int(regions[0].get("pageNumber", 1))


def _ranges(objs: list[dict]) -> list[tuple[int, int]]:
    out = []
    for o in objs:
        for sp in o.get("spans", []):
            out.append((sp["offset"], sp["offset"] + sp["length"]))
    return out


def _inside(span: dict, ranges: list[tuple[int, int]]) -> bool:
    start = span["offset"]
    return any(a <= start < b for a, b in ranges)


def _page_confidence(result: dict) -> dict[int, float]:
    conf = {}
    for p in result.get("pages", []):
        words = [w.get("confidence") for w in p.get("words", []) if w.get("confidence") is not None]
        if words:
            conf[p["pageNumber"]] = round(100 * statistics.mean(words), 1)
    return conf


def _table_rows(table: dict) -> tuple[list[str], list[list[str]]]:
    grid: dict[int, dict[int, str]] = {}
    header_rows = set()
    for cell in table.get("cells", []):
        grid.setdefault(cell["rowIndex"], {})[cell["columnIndex"]] = " ".join(cell.get("content", "").split())
        if cell.get("kind") == "columnHeader":
            header_rows.add(cell["rowIndex"])
    ncols = table.get("columnCount") or (max((max(r) for r in grid.values()), default=-1) + 1)
    rows = [[grid[r].get(c, "") for c in range(ncols)] for r in sorted(grid)]
    if not rows:
        return [], []
    hdr_idx = min(header_rows) if header_rows else 0
    return rows[hdr_idx], [r for i, r in enumerate(rows) if i != hdr_idx and any(r)]


def chunks_from_layout(result: dict, manual_name: str, describe_figure=None) -> list[dict]:
    slug = _slug(manual_name)
    tables, figures = result.get("tables", []), result.get("figures", [])
    table_ranges, figure_ranges = _ranges(tables), _ranges(figures)
    handwritten = _ranges([s for s in result.get("styles", []) if s.get("isHandwritten")])
    conf = _page_confidence(result)
    chunks: list[dict] = []

    def add(page: int, content: str, section: str | None, caption: str | None = None, hw: bool = False) -> None:
        n = sum(1 for c in chunks if c["page"] == page) + 1
        cid = f"{slug}_p{page}_c{n}"
        chunks.append(
            {
                "id": cid,
                "manual_name": manual_name,
                "page": page,
                "chunk_id": cid,
                "content": content,
                "section_title": section,
                "image_caption": caption,
                "extraction": "docintel",
                "ocr_confidence": conf.get(page),
                "handwritten": hw,
            }
        )

    # running text, grouped by section and page
    section: str | None = None
    buf: list[str] = []
    buf_page, buf_hw = 1, False

    def flush() -> None:
        nonlocal buf, buf_hw
        words = " ".join(buf).split()
        for i in range(0, len(words), MAX_WORDS):
            add(buf_page, " ".join(words[i : i + MAX_WORDS]), section, hw=buf_hw)
        buf, buf_hw = [], False

    for para in result.get("paragraphs", []):
        role = para.get("role")
        spans = para.get("spans", [])
        if role in SKIP_ROLES or (spans and (_inside(spans[0], table_ranges) or _inside(spans[0], figure_ranges))):
            continue
        page = _page_of(para)
        if role in HEADING_ROLES:
            flush()
            section = para["content"].strip()
            buf_page = page
            continue
        if buf and page != buf_page:
            flush()
        buf_page = page
        buf.append(para["content"].strip())
        buf_hw = buf_hw or any(_inside(sp, handwritten) for sp in spans)
    flush()

    for t in tables:
        header, rows = _table_rows(t)
        if not rows:
            continue
        page = _page_of(t)
        caption = (t.get("caption") or {}).get("content", "").strip() or "Table"
        md = "\n".join(
            ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
        )
        add(page, f"{caption}\n{md}", caption)
        for r in rows:
            add(page, f"{caption}. " + "; ".join(f"{h}: {v}" for h, v in zip(header, r, strict=False) if v), caption)

    content = result.get("content", "")
    for f in figures:
        page = _page_of(f)
        caption = (f.get("caption") or {}).get("content", "").strip() or "Figure"
        inner = " ".join(content[a:b] for a, b in _ranges([f])).strip()
        described = describe_figure(f, page) if describe_figure else None
        add(page, f"{caption}. Labels: {inner}" if inner else caption, caption, caption=described)
    return chunks


def analyze_pdf(path: Path, endpoint: str, key: str) -> dict:
    """Call prebuilt-layout and return the result as a dict."""
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
    from azure.core.credentials import AzureKeyCredential

    client = DocumentIntelligenceClient(endpoint, AzureKeyCredential(key))
    poller = client.begin_analyze_document("prebuilt-layout", AnalyzeDocumentRequest(bytes_source=path.read_bytes()))
    return poller.result().as_dict()


def figure_describer(pdf_path: Path, openai_client, deployment: str):
    """Describe a figure region with a vision model (crop by bounding polygon)."""
    import base64

    import pymupdf

    doc = pymupdf.open(pdf_path)

    def describe(figure: dict, page: int) -> str | None:
        try:
            poly = figure["boundingRegions"][0]["polygon"]  # inches on PDF input
            xs, ys = poly[0::2], poly[1::2]
            rect = pymupdf.Rect(min(xs) * 72, min(ys) * 72, max(xs) * 72, max(ys) * 72)
            png = doc[page - 1].get_pixmap(clip=rect, dpi=150).tobytes("png")
            resp = openai_client.chat.completions.create(
                model=deployment,
                temperature=0,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Describe this figure from a technical manual in 2-4 factual sentences. "
                                "Name components, connections and any ratings shown. Do not guess unreadable values.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()},
                            },
                        ],
                    }
                ],
            )
            return resp.choices[0].message.content.strip()
        except Exception as exc:  # captioning is best effort
            logger.warning("figure caption failed on page %s: %s", page, exc)
            return None

    return describe
