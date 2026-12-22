"""Ingestion: Document Intelligence result mapping and the local OCR path."""

import json
from pathlib import Path

import pytest

from ingestion.extract_docintel import chunks_from_layout

FIXTURE = Path(__file__).parent / "fixtures" / "layout_result.json"


@pytest.fixture(scope="module")
def di_chunks():
    return chunks_from_layout(json.loads(FIXTURE.read_text()), "FF-12_inspection.pdf")


def test_headers_footers_and_page_numbers_are_dropped(di_chunks):
    text = " ".join(c["content"] for c in di_chunks)
    assert "Field Form FF-12" not in text and "Page 1 of 2" not in text


def test_text_is_grouped_under_sections(di_chunks):
    visual = next(c for c in di_chunks if "oil leaks" in c["content"])
    assert visual["section_title"] == "1 Visual inspection" and visual["page"] == 1


def test_table_cells_become_rows_with_headers_not_loose_text(di_chunks):
    rows = [c for c in di_chunks if c["content"].startswith("Table 1 Measurements. ")]
    assert "Reading: Top-oil temperature; Value: 62 C; Limit: 95 C max" in rows[0]["content"]
    loose = [c for c in di_chunks if c["content"] == "Top-oil temperature"]
    assert not loose  # cell paragraphs are not duplicated as body text


def test_figure_and_handwriting(di_chunks):
    fig = next(c for c in di_chunks if c["content"].startswith("Figure 1"))
    assert "T1 500 kVA" in fig["content"] and fig["page"] == 2
    note = next(c for c in di_chunks if "recheck in 2 weeks" in c["content"])
    assert note["handwritten"] is True
    assert note["ocr_confidence"] == 69.0  # mean word confidence on page 2


def test_figure_describer_hook(di_chunks):
    chunks = chunks_from_layout(json.loads(FIXTURE.read_text()), "x.pdf", describe_figure=lambda f, p: "A sketch.")
    assert next(c for c in chunks if c["content"].startswith("Figure 1"))["image_caption"] == "A sketch."


def test_chunk_ids_are_unique_and_schema_complete(di_chunks):
    ids = [c["id"] for c in di_chunks]
    assert len(ids) == len(set(ids))
    for c in di_chunks:
        assert {"id", "manual_name", "page", "chunk_id", "content"} <= set(c) and c["content"]


def test_local_engine_ocrs_scanned_form(tmp_path):
    pytest.importorskip("pytesseract")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "samples"))
    import make_samples

    make_samples.OUT = tmp_path
    make_samples.main()
    from ingestion.extract_local import extract_pdf

    form = extract_pdf(tmp_path / "Battery_Inspection_Form_SCANNED.pdf")
    assert all(c["extraction"] == "tesseract" and c["ocr_confidence"] > 70 for c in form)
    assert any("17 2.11" in c["content"] for c in form)
    manual = extract_pdf(tmp_path / "Substation_Battery_Maintenance_Manual.pdf")
    assert any(
        c["section_title"] == "3 Inspection intervals" and "Limit: 1.200 to 1.225" in c["content"] for c in manual
    )
