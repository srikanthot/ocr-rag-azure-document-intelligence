"""Build the chunks file from a folder of PDFs.

    python -m ingestion.build_chunks --input samples/pdfs --output ingestion/output/chunks.json --engine local
    python -m ingestion.build_chunks --input manuals/ --engine docintel        # Azure AI Document Intelligence

Then either serve it offline (SEARCH_BACKEND=local LOCAL_CHUNKS_PATH=...) or
push it to Azure AI Search with `python -m ingestion.index_manuals --input ...`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_chunks")


def build(input_dir: Path, engine: str, caption_figures: bool = False) -> list[dict]:
    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no PDFs in {input_dir}")
    chunks: list[dict] = []
    for pdf in pdfs:
        if engine == "docintel":
            from ingestion.extract_docintel import analyze_pdf, chunks_from_layout, figure_describer

            s = get_settings()
            result = analyze_pdf(pdf, s.azure_doc_intelligence_endpoint, s.azure_doc_intelligence_key)
            describe = None
            if caption_figures:
                from openai import AzureOpenAI

                client = AzureOpenAI(
                    azure_endpoint=s.azure_openai_endpoint, api_key=s.azure_openai_api_key, api_version="2024-10-21"
                )
                describe = figure_describer(pdf, client, s.azure_openai_chat_deployment)
            new = chunks_from_layout(result, pdf.name, describe)
        else:
            from ingestion.extract_local import extract_pdf

            new = extract_pdf(pdf)
        log.info("%s: %d chunks", pdf.name, len(new))
        chunks += new
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="samples/pdfs")
    ap.add_argument("--output", default="ingestion/output/chunks.json")
    ap.add_argument("--engine", choices=["local", "docintel"], default="local")
    ap.add_argument(
        "--caption-figures", action="store_true", help="describe figures with Azure OpenAI vision (docintel only)"
    )
    args = ap.parse_args()
    chunks = build(Path(args.input), args.engine, args.caption_figures)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chunks, indent=2))
    log.info("wrote %d chunks to %s", len(chunks), out)


if __name__ == "__main__":
    main()
