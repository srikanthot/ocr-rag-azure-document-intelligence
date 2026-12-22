"""Write two sample manuals to samples/pdfs (fictional "Contoso Energy" content).

* Substation_Battery_Maintenance_Manual.pdf  native PDF with sections and a table
* Battery_Inspection_Form_SCANNED.pdf          image-only scan (skewed, noisy) with a table: needs OCR

    python samples/make_samples.py
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import pymupdf
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).parent / "pdfs"
ST = getSampleStyleSheet()
GRID = TableStyle(
    [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]
)


def _p(text, style="BodyText"):
    return Paragraph(text, ST[style])


def manual(path: Path) -> None:
    SimpleDocTemplate(str(path), pagesize=LETTER).build(
        [
            _p("Contoso Energy - Substation Battery Maintenance Manual", "Title"),
            _p("1 Overview", "Heading1"),
            _p(
                "Each substation has a 125 VDC battery of 60 vented lead-acid cells that supplies relay and breaker trip circuits."
            ),
            _p("2 Float voltage", "Heading1"),
            _p(
                "Maintain the float voltage at 2.25 volts per cell, which is 135 VDC for the 60-cell string. "
                "Equalize charge at 2.33 volts per cell for 24 hours when any cell is below 2.13 volts."
            ),
            _p("3 Inspection intervals", "Heading1"),
            Table(
                [
                    ["Check", "Interval", "Limit"],
                    ["Pilot cell voltage", "Monthly", "2.13 V minimum"],
                    ["Specific gravity", "Quarterly", "1.200 to 1.225"],
                    ["Connection resistance", "Annual", "20 percent above baseline"],
                    ["Capacity test", "Every 5 years", "80 percent of rated capacity"],
                ],
                style=GRID,
            ),
            Spacer(1, 8),
            _p("4 Safety", "Heading1"),
            _p(
                "WARNING: Batteries release hydrogen. Ventilate the room and keep sparks and flames away. "
                "Wear a face shield and acid-resistant gloves when checking specific gravity."
            ),
        ]
    )


def scanned_form(path: Path, seed: int = 3) -> None:
    tmp = path.with_suffix(".src.pdf")
    SimpleDocTemplate(str(tmp), pagesize=LETTER).build(
        [
            _p("Contoso Energy - Battery Inspection Form", "Title"),
            _p("1 Station details", "Heading1"),
            _p("Station: North Yard. Battery bank B2, 60 cells, installed 2019."),
            _p("2 Readings", "Heading1"),
            Table(
                [
                    ["Cell", "Voltage", "Specific gravity"],
                    ["1", "2.24", "1.215"],
                    ["17", "2.11", "1.190"],
                    ["42", "2.25", "1.220"],
                ],
                style=GRID,
            ),
            Spacer(1, 8),
            _p("3 Findings", "Heading1"),
            _p("Cell 17 is below the 2.13 V minimum. Equalize charge scheduled and cell to be retested in 7 days."),
        ]
    )
    rnd = random.Random(seed)
    src, out = pymupdf.open(tmp), pymupdf.open()
    for page in src:
        pix = page.get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples).convert("L")
        img = img.rotate(rnd.uniform(-0.8, 0.8), fillcolor=255).filter(ImageFilter.GaussianBlur(0.6))
        px = img.load()
        for _ in range(3000):
            px[rnd.randrange(img.width), rnd.randrange(img.height)] = 120
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        p = out.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=buf.getvalue())
    out.save(path)
    src.close()
    tmp.unlink()


def main() -> list[Path]:
    OUT.mkdir(parents=True, exist_ok=True)
    paths = [OUT / "Substation_Battery_Maintenance_Manual.pdf", OUT / "Battery_Inspection_Form_SCANNED.pdf"]
    manual(paths[0])
    scanned_form(paths[1])
    for p in paths:
        print("wrote", p)
    return paths


if __name__ == "__main__":
    main()
